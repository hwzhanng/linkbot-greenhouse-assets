"""Acquire RGB and metric optical-axis depth from aisle survey stations."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from isaacsim import SimulationApp

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--plant", action="append")
parser.add_argument("--all", action="store_true")
args = parser.parse_args()
app = SimulationApp(
    {"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False, "width": 640, "height": 512}
)
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, UsdGeom, UsdLux
from crop_vision import detect
import json


def run():
    out = HERE / "results/harvest/camera"
    out.mkdir(parents=True, exist_ok=True)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World/Asset").GetPrim().GetReferences().AddReference(
        str(HERE / "scenes/greenhouse.usda")
    )
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(1700)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1000)
    sun.AddRotateXYZOp().Set((28, -34, -22))
    lamp = UsdLux.RectLight.Define(stage, "/World/Lamp")
    lamp.CreateWidthAttr(0.62)
    lamp.CreateHeightAttr(0.55)
    lamp.CreateIntensityAttr(1400)
    lop = lamp.AddTransformOp()
    cam = UsdGeom.Camera.Define(stage, "/World/Survey")
    cam.CreateHorizontalApertureAttr(36)
    cam.CreateVerticalApertureAttr(28.8)
    focal = 30.0
    cam.CreateFocalLengthAttr(focal)
    cam.CreateClippingRangeAttr((0.018, 30))
    op = cam.AddTransformOp()
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(str(cam.GetPath()), (640, 512))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    for a in (rgb, depth):
        a.attach([product])
    for _ in range(35):
        app.update()
    plants = args.plant or (
        ["R%02d-P%02d" % (r, p) for r in range(1, 7) for p in range(1, 23)] if args.all else ["R03-P04"]
    )
    for plant in plants:
        r, p = int(plant[1:3]), int(plant[5:7])
        x = [-3.50, -2.15, -0.80, 0.80, 2.15, 3.50][r - 1]
        y = -5.61 + (p - 1) * 0.54
        sgn = 1 if r % 2 else -1
        candidates = []
        for shot, angle in enumerate([-0.11, 0.18]):
            target = np.array([x, y, 0.946])
            eye = target + [0.63 * sgn, angle, 0.025]
            mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
            op.Set(mat)
            lp = Gf.Matrix4d(mat)
            lp.SetTranslateOnly(Gf.Vec3d(*(eye + [0, -0.10, 0.18])))
            lop.Set(lp)
            rep.orchestrator.step(rt_subframes=5, delta_time=0, pause_timeline=True)
            color = np.asarray(rgb.get_data())[:, :, :3].copy()
            z = np.asarray(depth.get_data()).reshape(512, 640).copy()
            if color.std() < 5 or not np.any(np.isfinite(z)):
                raise RuntimeError("Missing RGB-D frame")
            label = f"{plant}_v{shot}"
            Image.fromarray(color).save(out / (label + ".jpg"), quality=93)
            np.savez_compressed(
                out / (label + ".npz"), depth=z, camera_to_world=np.asarray(mat), focal_px=focal * 640 / 36
            )
            proposals = detect(color, z, np.asarray(mat), focal * 640 / 36, target)
            candidates.extend(dict(q, view=shot) for q in proposals)
        (out / (plant + ".json")).write_text(json.dumps(candidates, indent=2))
        print(plant, len(candidates), flush=True)
    for a in (rgb, depth):
        a.detach([product])
    product.destroy()


try:
    run()
except Exception:
    import os, sys, traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close()
