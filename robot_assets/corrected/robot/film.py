"""Isaac Sim RTX replay of recorded articulation, tomato shell and native plant poses."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from isaacsim import SimulationApp

p = argparse.ArgumentParser()
p.add_argument("--run", default="crop480")
args = p.parse_args()
app = SimulationApp(
    {
        "headless": True,
        "renderer": "RayTracedLighting",
        "multi_gpu": False,
        "width": 960,
        "height": 540,
    }
)
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, UsdGeom as G, UsdLux, Vt

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CROP = Path(os.environ.get("LINKBOT_CROP", "/home/descfly/linkagent/physics"))
sys.path.insert(0, str(CROP))
from soft_fruit import activate_fruits


def vec(x):
    return Gf.Vec3d(*map(float, x))


def mat(p):
    return (
        Gf.Matrix4d(1)
        .SetRotate(Gf.Quatd(float(p[6]), vec(p[3:6])))
        .SetTranslateOnly(vec(p[:3]))
    )


def look(a, z):
    return Gf.Matrix4d().SetLookAt(vec(a), vec(z), vec((0, 0, 1))).GetInverse()


def run():
    tag = args.run
    data = np.load(OUT / (tag + ".npz"))
    summary = json.loads((OUT / (tag + ".json")).read_text())
    core = summary["target"]
    params = json.loads((HERE / "parameters.json").read_text())
    inv = json.loads((HERE.parent / "rebuilt/inventory.json").read_text())
    zero = {r["name"]: np.array(r["pose"]) for r in inv["links"]}
    stage = omni.usd.get_context().get_stage()
    G.SetStageUpAxis(stage, "Z")
    G.SetStageMetersPerUnit(stage, 1.0)
    root = G.Xform.Define(stage, "/World/Crop")
    root.GetPrim().GetReferences().AddReference(str(CROP / "scenes/greenhouse.usda"))
    ent = activate_fruits(stage, "/World/Crop", [summary["id"]])[core]
    robot = G.Xform.Define(stage, "/World/Robot")
    robot.GetPrim().GetReferences().AddReference(
        str(HERE.parent / "rebuilt/shells.usdc")
    )
    links = list(data["links"])
    bodies = []
    pads = []
    for n, r in params["physical_parts"].items():
        if not r["mass_kg"]:
            continue
        owner = r["owner"]
        local = np.linalg.inv(zero[owner]) @ zero[n]
        op = G.Xformable(stage.GetPrimAtPath("/World/Robot/" + n)).MakeMatrixXform()
        bodies.append((op, links.index(owner), Gf.Matrix4d(*local.T.ravel())))
        if n in params["pads"]:
            mesh = G.Mesh(stage.GetPrimAtPath("/World/Robot/" + n + "/Shell"))
            pts = np.array(mesh.GetPointsAttr().Get())
            s = params["pads"][n]
            blend = np.clip((pts @ np.array(s["normal"]) - s["split_m"]) / 0.001, 0, 1)
            pads.append((mesh, pts, blend, links.index(n), links.index(n + "_pad")))
    others = []
    cache = G.XformCache()
    for kind in ("Fruit", "Leaf", "Pedicel", "Truss", "Branch"):
        for idx, path in enumerate(data[kind + "_paths"]):
            pp = stage.GetPrimAtPath(str(path))
            parent = cache.GetParentToWorldTransform(pp).GetInverse()
            others.append((G.Xformable(pp).MakeMatrixXform(), parent, kind, idx))
    cam = G.Camera.Define(stage, "/World/Camera")
    op = cam.AddTransformOp()
    cam.CreateFocalLengthAttr(33.0)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr((0.009, 70.0))
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(1450)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(880)
    sun.AddRotateXYZOp().Set((28, -34, -22))
    light = UsdLux.RectLight.Define(stage, "/World/Key")
    light.CreateIntensityAttr(1600)
    light.CreateWidthAttr(0.72)
    light.CreateHeightAttr(0.48)
    lamp = light.AddTransformOp()
    rep.orchestrator.set_capture_on_play(False)
    prod = rep.create.render_product(str(cam.GetPath()), (960, 540))
    anno = rep.AnnotatorRegistry.get_annotator("rgb")
    anno.attach([prod])
    fi = list(data["Fruit_paths"]).index("/World/Crop/Context/SimFruit/" + core)
    center = np.array(summary["measured_detection"]["center"])
    bp = data["poses"][0, links.index("base_link"), :3]
    side = bp - center
    side[2] = 0
    side /= np.linalg.norm(side)
    lat = np.cross([0, 0, 1], side)
    op.Set(look(center + side * 1.5 + lat * 0.85 + [0, 0, 0.52], center))
    lamp.Set(look(center + side * 0.72 + lat * 0.3 + [0, 0, 0.6], center))
    for _ in range(35):
        app.update()
    sums = {}
    peak_link = {}
    with (OUT / (tag + "_contacts.csv")).open() as f:
        for r in csv.DictReader(f):
            if r["organ"] == core:
                k = int(r["step"])
                force = float(r["normal_N"])
                sums[k] = sums.get(k, 0) + force
                peak_link[k] = max(peak_link.get(k, 0.0), force)
    quarter = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 20
    )
    temp = OUT / (tag + "_rtx.partial.mp4")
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
            "960x540",
            "-framerate",
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp),
        ],
        stdin=subprocess.PIPE,
    )

    def label(im, txt):
        d = ImageDraw.Draw(im, "RGBA")
        d.rectangle([0, 493, 960, 540], fill=(12, 21, 23, 230))
        d.text((15, 502), txt, font=quarter, fill="white")
        encoder.stdin.write(im.tobytes())

    det = summary["measured_detection"]
    im = Image.open(CROP / "results/harvest/camera/R02-P03_v0.jpg").convert("RGB")
    u, v = det["uv"]
    r = det["radius_px"]
    ImageDraw.Draw(im).ellipse(
        (u - r, v - r, u + r, v + r), outline=(255, 220, 70), width=3
    )
    survey = Image.new("RGB", (960, 540), (16, 22, 24))
    survey.paste(im.resize((630, 504)), (165, 0))
    for _ in range(22):
        label(survey.copy(), "Isaac Sim RGB-D  ·  R02-P03/T02.02  ·  渲染相机观测")
    order = np.argsort(data["patch_paths"])
    for frame, i in enumerate(
        np.r_[np.zeros(18, dtype=int), np.arange(0, len(data["t"]), 2)]
    ):
        t = data["t"][i]
        pose = data["poses"][i]
        current = data["Fruit"][i, fi]
        for o, j, h in bodies:
            o.Set(h * mat(pose[j]))
        for m, pts, blend, idx, pidx in pads:
            delta = (
                Rotation.from_quat(pose[idx, 3:])
                .inv()
                .apply(pose[pidx, :3] - pose[idx, :3])
            )
            m.GetPointsAttr().Set(
                Vt.Vec3fArray.FromNumpy((pts + blend[:, None] * delta).astype("f"))
            )
        for o, parent, k, j in others:
            o.Set(mat(data[k][i, j]) * parent)
        rot = Rotation.from_quat(current[3:]).inv()
        sectors = data["patch"][i, order]
        local = rot.apply(sectors[:, :3] - current[:3])
        rel = (rot * Rotation.from_quat(sectors[:, 3:])).as_matrix()
        delta = ent["weights"] @ (local - ent["locations"])
        for j, rr in enumerate(rel):
            delta += ent["weights"][:, j, None] * (
                (ent["local"] - ent["locations"][j]) @ (rr - np.eye(3)).T
            )
        ent["drawable"].GetPointsAttr().Set(
            Vt.Vec3fArray.FromNumpy(
                (ent["raw"] + delta @ ent["inv_visual"]).astype("f")
            )
        )
        z = np.clip((frame - 4) / 28, 0, 1)
        z = z * z * (3 - 2 * z)
        aim = center.copy()
        after = summary["detached_at_s"]
        if after is not None and t > after:
            aim += np.clip((t - after) * 3, 0, 1) * (current[:3] - center) * 0.70
        far = bp + 1.65 * side + 1.0 * lat + [0, 0, 0.70]
        near = aim + 0.20 * side + 0.37 * lat + [0, 0, 0.115]
        if after is not None and t > after:
            wide = np.clip((t - after) / 0.55, 0, 1)
            wide = wide * wide * (3 - 2 * wide)
            near = (1 - wide) * near + wide * (
                center + 0.72 * side + 0.55 * lat + [0, 0, 0.63]
            )
        eye = far * (1 - z) + near * z
        aim = (bp * 0.45 + center * 0.55 - [0, 0, 0.14]) * (1 - z) + aim * z
        if after is not None and summary.get("ground_contacts") and t > after:
            follow = float(
                np.clip((np.linalg.norm(current[:3] - center) - 0.10) / 0.25, 0.0, 1.0)
            )
            follow = follow * follow * (3.0 - 2.0 * follow)
            target_eye = current[:3] + 0.18 * side + 0.21 * lat + [0.0, 0.0, 0.27]
            eye = (1.0 - follow) * eye + follow * target_eye
            aim = (1.0 - follow) * aim + follow * current[:3]
        op.Set(look(eye, aim))
        lamp.Set(look(eye + [0, 0, 0.24], aim))
        rep.orchestrator.step(
            rt_subframes=4 if frame == 0 else 1, delta_time=0, pause_timeline=True
        )
        rgb = np.asarray(anno.get_data())[:, :, :3]
        if rgb.shape != (540, 960, 3) or rgb.std() <= 5:
            eye = center + 0.9 * side - 0.50 * lat + [0, 0, 0.85]
            op.Set(look(eye, aim))
            lamp.Set(look(eye + [0, 0, 0.15], aim))
            rep.orchestrator.step(rt_subframes=3, delta_time=0, pause_timeline=True)
            rgb = np.asarray(anno.get_data())[:, :, :3]
        assert rgb.shape == (540, 960, 3) and rgb.std() > 5, (frame, t)
        im = Image.fromarray(np.ascontiguousarray(rgb))
        state = "在株" if data["stem"][i, 2] else "已断离"
        step = round(t * summary["hz"])
        load = sums.get(step, 0.0)
        badge = ImageDraw.Draw(im, "RGBA")
        txt = f"{summary['hz']} Hz"
        if peak_link.get(step, 0) > 20:
            txt += "  ·  单部件力超出 20 N 校准范围"
        badge.text(
            (14, 12),
            txt,
            font=quarter,
            fill="white",
            stroke_width=2,
            stroke_fill=(20, 25, 24),
        )
        label(
            im,
            f"Isaac Sim RTX   {t:4.2f} s    {summary['id']}   {state}    机器人对目标法向接触合计 {load:.1f} N",
        )
        if frame in (8, 94):
            im.save(OUT / (tag + f"_frame{frame}.jpg"), quality=92)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError("encoder failed")
    temp.replace(OUT / (tag + "_rtx.mp4"))
    anno.detach([prod])
    prod.destroy()


try:
    run()
except BaseException:
    import traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
