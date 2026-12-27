"""RTX replay of the finger, fruit surface and table poses recorded by grasp_station.py."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/elasticity"
SIZE = (1280, 720)
app = SimulationApp(
    {
        "headless": True,
        "renderer": "RayTracedLighting",
        "multi_gpu": False,
        "width": SIZE[0],
        "height": SIZE[1],
        "hide_ui": True,
    }
)

import carb
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom, UsdLux, Vt
from soft_fruit import activate_fruits


def vector(values):
    return Gf.Vec3d(*map(float, values))


def film():
    info = json.loads((OUT / "station_grasp_480hz.json").read_text())
    if not info["pass"]:
        raise ValueError("A successful grip is required for this replay.")
    data = np.load(OUT / "station_grasp_480hz.npz")
    table, pads, skin, trace = (data[key] for key in ("table", "pads", "skin", "trace"))
    stage = omni.usd.get_context().get_stage()
    base = "/World/Asset"
    UsdGeom.Xform.Define(stage, base).GetPrim().GetReferences().AddReference(
        str(HERE / "scenes/greenhouse.usda")
    )
    fruit = activate_fruits(stage, base, ["TS-F021"])["TS_F021"]
    cache = UsdGeom.XformCache()
    fruit_ops = []
    names = list(data["keys"])
    for name in names:
        prim = stage.GetPrimAtPath(base + "/Station/Fruit/" + name)
        inv = cache.GetParentToWorldTransform(prim).GetInverse()
        fruit_ops.append((UsdGeom.Xformable(prim).MakeMatrixXform(), inv))
    pad_ops = []
    for i in range(2):
        pad = UsdGeom.Cube.Define(stage, f"/World/Pad{i}")
        pad.CreateSizeAttr(1.0)
        pad.CreateDisplayColorAttr([Gf.Vec3f(0.044, 0.19, 0.29)])
        pad_ops.append(pad.AddTranslateOp())
        pad.AddScaleOp().Set(vector(data["pad_size"]))
    center = table[0, names.index("TS_F021"), :3]
    target = center + np.array([0, 0, 0.028])
    eye = target + np.array([0.110, -0.342, 0.166])
    cam = UsdGeom.Camera.Define(stage, "/World/InspectionView")
    cam.AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(vector(eye), vector(target), Gf.Vec3d(0, 0, 1)).GetInverse()
    )
    cam.CreateHorizontalApertureAttr(36)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateFocalLengthAttr(32)
    cam.CreateClippingRangeAttr((0.005, 150))
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(1400)
    key = UsdLux.RectLight.Define(stage, "/World/Window")
    key.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(vector(target + [0.22, -0.40, 0.46]), vector(target), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    key.CreateWidthAttr(0.52)
    key.CreateHeightAttr(0.40)
    key.CreateIntensityAttr(1950)
    settings = carb.settings.get_settings()
    settings.set("/rtx/post/tonemap/op", 4)
    settings.set("/rtx/post/aa/op", 3)
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(str(cam.GetPath()), SIZE)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    for _ in range(40):
        app.update()
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    large = ImageFont.truetype(font, 29)
    small = ImageFont.truetype(font, 23)
    movie = OUT / "station_grasp_isaac_sim.mp4"
    partial = movie.with_suffix(".partial.mp4")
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
            "1280x720",
            "-framerate",
            "30",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(partial),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i, frame in enumerate(table):
            for (op, inv), pose in zip(fruit_ops, frame):
                m = Gf.Matrix4d(1).SetRotate(Gf.Quatd(float(pose[6]), vector(pose[3:6])))
                op.Set(m.SetTranslateOnly(vector(pose[:3])) * inv)
            for op, pose in zip(pad_ops, pads[i]):
                op.Set(vector(pose[:3]))
            verts = fruit["raw"] + (fruit["weights"] @ skin[i]) @ fruit["inv_visual"]
            fruit["drawable"].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts.astype("f")))
            rep.orchestrator.step(rt_subframes=9 if i == 0 else 2, delta_time=0, pause_timeline=True)
            pixels = np.asarray(rgb.get_data())
            if pixels.shape[:2] != (720, 1280) or pixels[::8, ::8, :3].std() < 6:
                raise RuntimeError("Empty RTX frame")
            im = Image.fromarray(np.ascontiguousarray(pixels[:, :, :3]))
            row = trace[round(i * float(data["hz"]) / float(data["fps"]))]
            t, _, _, height, left, right, offset = row[:7]
            phase = (
                "夹紧"
                if t < 1
                else "提升"
                if t < 1.85
                else "悬停"
                if t < 2.6
                else "放回"
                if t < 3.45
                else "松开"
            )
            draw = ImageDraw.Draw(im, "RGBA")
            draw.rectangle((0, 618, 1280, 720), fill=(17, 25, 29, 231))
            draw.text((35, 625), f"TS-F021  红熟番茄     {phase}", font=large, fill="white")
            draw.text(
                (36, 671),
                f"左指  {left:.1f} N      右指  {right:.1f} N       提升  {height * 1000:.1f} mm       果面最大位移  {offset * 1000:.2f} mm",
                font=small,
                fill=(226, 239, 237),
            )
            draw.text((997, 666), "Isaac Sim   ·   0.5× 回放", font=small, fill=(199, 219, 217))
            if i == 120:
                im.save(OUT / "station_grasp_held.jpg", quality=92)
            encoder.stdin.write(im.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("Video encoding failed")
        os.replace(partial, movie)
    finally:
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        rgb.detach([product])
        product.destroy()
    print(f"Saved {movie} with {len(table)} frames", flush=True)


try:
    film()
except Exception:
    import sys, traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close()
