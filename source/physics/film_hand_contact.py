"""Render a measured round-tip compression in Isaac Sim RTX from the saved 960 Hz poses."""

import json
import os
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont
from isaacsim import SimulationApp

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/hand_contact"
W, H = 1152, 648
app = SimulationApp(
    {
        "headless": True,
        "renderer": "RayTracedLighting",
        "multi_gpu": False,
        "width": W,
        "height": H,
    }
)
import carb
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade, Vt
from soft_fruit import activate_fruits


def vec(p):
    return Gf.Vec3d(*map(float, p))


def film():
    with np.load(OUT / "red_tip_motion.npz") as data:
        poses, pads, ticks, trace = (
            data[n] for n in ("patches", "pads", "ticks", "trace")
        )
        fid = str(data["fruit"])
        zero = float(data["zero"])
        hz = float(data["hz"])
        if (
            str(data["asset_version"])
            != json.loads((OUT / "asset_audit.json").read_text())["asset_version"]
        ):
            raise ValueError("Render trajectory must match the current crop")
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    asset = UsdGeom.Xform.Define(stage, "/World/Source")
    asset.GetPrim().GetReferences().AddReference(str(HERE / "scenes/greenhouse.usda"))
    entry = next(iter(activate_fruits(stage, "/World/Source", [fid]).values()))
    source = stage.GetPrimAtPath(entry["rigid_path"])
    # Keep the authored source materials, UVs and calyx, on a single visible specimen.
    shown = UsdGeom.Xform.Define(stage, "/World/Specimen")
    shown.GetPrim().GetReferences().AddInternalReference(source.GetPath())
    shown.MakeMatrixXform().Set(Gf.Matrix4d(1))
    for prim in Usd.PrimRange(source):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
            continue
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if material:
            path = prim.GetPath().ReplacePrefix(source.GetPath(), shown.GetPath())
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(material)
    asset.MakeInvisible()
    path = entry["drawable"].GetPath().ReplacePrefix(source.GetPath(), shown.GetPath())
    drawmesh = UsdGeom.Mesh.Get(stage, path)
    probes = []
    for side, sign in (("Left", -1), ("Right", 1)):
        rig = UsdGeom.Xform.Define(stage, "/World/" + side)
        probes.append(rig.AddTranslateOp())
        tip = UsdGeom.Sphere.Define(stage, "/World/" + side + "/Tip")
        tip.CreateRadiusAttr(0.008)
        tip.CreateDisplayColorAttr([(0.055, 0.29, 0.34)])
        stem = UsdGeom.Cylinder.Define(stage, "/World/" + side + "/Mount")
        stem.CreateAxisAttr("X")
        stem.CreateRadiusAttr(0.004)
        stem.CreateHeightAttr(0.065)
        stem.AddTranslateOp().Set(vec((sign * 0.039, 0, 0)))
        stem.CreateDisplayColorAttr([(0.21, 0.27, 0.30)])
    floor = UsdGeom.Cube.Define(stage, "/World/Bench")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(vec((0, 0, -0.067)))
    floor.AddScaleOp().Set((3, 3, 0.009))
    floor.CreateDisplayColorAttr([(0.13, 0.15, 0.16)])
    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    target = np.array([0.0, 0.0, -0.001])
    eye = np.array([0.026, -0.215, 0.073])
    cam.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(vec(eye), vec(target), vec([0, 0, 1])).GetInverse()
    )
    cam.CreateFocalLengthAttr(43.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr((0.002, 15.0))
    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1050)
    key = UsdLux.RectLight.Define(stage, "/World/Window")
    key.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(vec([-0.16, -0.26, 0.36]), vec(target), vec([0, 0, 1]))
        .GetInverse()
    )
    key.CreateWidthAttr(0.24)
    key.CreateHeightAttr(0.17)
    key.CreateIntensityAttr(1800)
    settings = carb.settings.get_settings()
    settings.set("/rtx/post/tonemap/op", 4)
    settings.set("/rtx/post/aa/op", 3)
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(str(cam.GetPath()), (W, H))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    for _ in range(45):
        app.update()
    fonts = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    a = ImageFont.truetype(fonts, 25)
    b = ImageFont.truetype(fonts, 20)
    partial = OUT / "red_tip.partial.mp4"
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{W}x{H}",
            "-framerate",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i, (pose, pad, idx) in enumerate(zip(poses, pads, ticks)):
            delta = entry["weights"] @ (pose[:, :3] - entry["locations"])
            for j, m in enumerate(
                Rotation.from_quat(pose[:, 3:]).as_matrix() - np.eye(3)
            ):
                delta += entry["weights"][:, j, None] * (
                    (entry["local"] - entry["locations"][j]) @ m.T
                )
            drawmesh.GetPointsAttr().Set(
                Vt.Vec3fArray.FromNumpy(
                    (entry["raw"] + delta @ entry["inv_visual"]).astype("f")
                )
            )
            for op, xyz in zip(probes, pad):
                op.Set(vec(xyz))
            rep.orchestrator.step(
                rt_subframes=9 if i == 0 else 2, delta_time=0, pause_timeline=True
            )
            arr = np.asarray(rgb.get_data())
            if arr.shape[:2] != (H, W) or arr[::8, ::8, :3].std() < 5:
                raise RuntimeError("Empty RTX frame")
            im = Image.fromarray(np.ascontiguousarray(arr[:, :, :3]))
            t, load, gap, nl, nr, left, right = trace[idx]
            d = ImageDraw.Draw(im, "RGBA")
            d.rectangle((0, H - 83, W, H), fill=(18, 26, 30, 235))
            d.text(
                (24, H - 81), f"红熟果 {fid}   ·   16 mm 圆头对压", font=a, fill="white"
            )
            if min(nl, nr) > 0.08:
                reading = f"两侧总压缩 {max(0.0, gap - zero):.2f} mm"
            else:
                reading = "指腹脱开"
            d.text(
                (24, H - 41),
                f"左侧 {left:.1f} N    右侧 {right:.1f} N    {reading}",
                font=b,
                fill=(212, 232, 232),
            )
            d.text(
                (W - 292, H - 42),
                f"Isaac Sim RTX   ·   0.5×    {t:.2f} s",
                font=b,
                fill=(212, 232, 232),
            )
            if i in (2, 144):
                im.save(
                    OUT / ("red_tip_rest.jpg" if i == 2 else "red_tip_loaded.jpg"),
                    quality=94,
                )
            encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed")
        partial.replace(OUT / "red_tip_isaac_sim.mp4")
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        rgb.detach([product])
        product.destroy()
    print(f"RTX replay recorded {len(ticks)} frames", flush=True)


try:
    film()
except Exception:
    import sys, traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close()
