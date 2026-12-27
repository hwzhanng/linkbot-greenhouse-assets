"""Record the RGB-D acquisition and RTX replay from the retained on-vine trials."""

from pathlib import Path
import argparse
import json, subprocess, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from isaacsim import SimulationApp

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/harvest"
SIZE = (1280, 720)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--runs",
    nargs="+",
    default=["measured_close_960hz", "measured_approach", "measured_480hz", "measured_slip"],
)
parser.add_argument("--plant", default="R03-P04")
parser.add_argument("--movie", type=Path, default=OUT / "occluded_cluster_isaac_sim.mp4")
args = parser.parse_args()
app = SimulationApp(
    {
        "headless": True,
        "renderer": "RayTracedLighting",
        "multi_gpu": False,
        "width": 1280,
        "height": 720,
        "hide_ui": True,
    }
)
import omni.usd, omni.replicator.core as rep
from pxr import Gf, UsdGeom, UsdLux, Vt
from soft_fruit import activate_fruits


def vec(v):
    return Gf.Vec3d(*map(float, v))


def look(e, c):
    return Gf.Matrix4d().SetLookAt(vec(e), vec(c), Gf.Vec3d(0, 0, 1)).GetInverse()


def world_pose(p):
    return Gf.Matrix4d(1).SetRotate(Gf.Quatd(float(p[6]), vec(p[3:6]))).SetTranslateOnly(vec(p[:3]))


font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
title = ImageFont.truetype(font, 30)
body = ImageFont.truetype(font, 21)


def band(img, heading, detail):
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle((0, 622, 1280, 720), fill=(12, 21, 23, 236))
    d.text((28, 629), heading, font=title, fill="white")
    d.text((29, 676), detail, font=body, fill=(212, 235, 228))
    return img


def film():
    runs = [tuple(v.split("@", 1)) if "@" in v else (v, args.plant) for v in args.runs]
    records = json.loads((HERE / "build/canopy_organs.json").read_text())

    def nearby(path, plant):
        return any(
            p.replace("-", "_") in str(path)
            for p in [
                plant,
                plant[:5] + f"{int(plant[5:]) - 1:02d}",
                plant[:5] + f"{int(plant[5:]) + 1:02d}",
            ]
        )

    all_soft = set()
    all_paths = set()
    all_tools = set()
    for run, plant in runs:
        with np.load(OUT / run / "replay.npz") as sample:
            all_soft.update(str(k) for k in sample["soft_keys"] if nearby(k, plant))
            all_paths.update(str(k) for k in sample["paths"] if nearby(k, plant))
            all_tools.update(str(k) for k in sample["tool_paths"] if nearby(k, plant))
    stage = omni.usd.get_context().get_stage()
    base = "/World/Asset"
    UsdGeom.Xform.Define(stage, base).GetPrim().GetReferences().AddReference(
        str(HERE / "scenes/greenhouse.usda")
    )
    active = activate_fruits(stage, base, [records[str(k)]["id"] for k in sorted(all_soft)])
    cache = UsdGeom.XformCache()
    ops = {}
    for path in sorted(all_paths):
        prim = stage.GetPrimAtPath(str(path))
        ops[str(path)] = (
            UsdGeom.Xformable(prim).MakeMatrixXform(),
            cache.GetParentToWorldTransform(prim).GetInverse(),
        )
    toolops = {}
    for path in sorted(all_tools):
        path = str(path)
        xf = UsdGeom.Xform.Define(stage, path)
        toolops[path] = xf.MakeMatrixXform()
        if path.endswith("Wrist"):
            parts = [("Palm", (0.095, 0, 0), (0.025, 0.173, 0.027), (0.11, 0.15, 0.18))]
        elif path.endswith("Carriage"):
            parts = [("Guide", (0.133, 0, 0), (0.025, 0.033, 0.030), (0.25, 0.29, 0.31))]
        else:
            sign = -1 if path.endswith("0") else 1
            parts = [
                ("Face", (0.0, 0.0, 0.0), (0.044, 0.012, 0.036), (0.035, 0.20, 0.31)),
                ("Arm", (0.053, sign * 0.003, 0.0), (0.064, 0.010, 0.020), (0.31, 0.38, 0.41)),
            ]
            parts.extend(
                [
                    ("Lower", (0, -sign * 0.004, -0.022), (0.043, 0.011, 0.017), (0.035, 0.20, 0.31)),
                    ("Upper", (0, -sign * 0.004, 0.022), (0.043, 0.011, 0.017), (0.035, 0.20, 0.31)),
                ]
            )
        for name, loc, size, color in parts:
            cube = UsdGeom.Cube.Define(stage, path + "/" + name)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(vec(loc))
            if name in ("Lower", "Upper"):
                cube.AddRotateXOp().Set(float((1 if name == "Lower" else -1) * sign * 28))
            cube.AddScaleOp().Set(vec(size))
            cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
    sky.CreateIntensityAttr(1850)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1150)
    sun.AddRotateXYZOp().Set((29, -35, -28))
    light = UsdLux.RectLight.Define(stage, "/World/Window")
    lp = light.AddTransformOp()
    light.CreateWidthAttr(0.52)
    light.CreateHeightAttr(0.42)
    light.CreateIntensityAttr(2300)
    cam = UsdGeom.Camera.Define(stage, "/World/Lens")
    op = cam.AddTransformOp()
    cam.CreateFocalLengthAttr(32)
    cam.CreateHorizontalApertureAttr(36)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr((0.008, 120))
    rep.orchestrator.set_capture_on_play(False)
    product = (
        rep.create_render_product(str(cam.GetPath()), SIZE)
        if hasattr(rep, "create_render_product")
        else rep.create.render_product(str(cam.GetPath()), SIZE)
    )
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    for _ in range(28):
        app.update()
    movie = args.movie
    tmp = movie.with_suffix(".partial.mp4")
    enc = subprocess.Popen(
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
            "24",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )

    def acquisition(det, plant):
        source = OUT / "camera" / f"{plant}_v{det['view']}"
        im = Image.open(source.with_suffix(".jpg")).convert("RGB")
        z = np.load(source.with_suffix(".npz"))["depth"]
        val = np.clip((1.04 - np.where(np.isfinite(z), z, 2.0)) / 0.77, 0, 1)
        depth = Image.fromarray(np.uint8(255 * np.stack((val**2, val, np.sqrt(val)), axis=-1)))
        for pic in (im, depth):
            d = ImageDraw.Draw(pic)
            u, w = det["uv"]
            rad = det["radius_px"]
            d.ellipse((u - rad, w - rad, u + rad, w + rad), outline=(253, 218, 95), width=3)
            d.line((u - 7, w, u + 7, w), fill="white", width=2)
            d.line((u, w - 7, u, w + 7), fill="white", width=2)
        page = Image.new("RGB", SIZE, (19, 30, 32))
        page.paste(im, (0, 62))
        page.paste(depth, (640, 62))
        draw = ImageDraw.Draw(page)
        draw.text((25, 14), "定位相机   RGB", font=title)
        draw.text((665, 14), "光轴深度    近亮远暗", font=title)
        return band(
            page,
            f"{plant}  在株红熟果",
            f"圆圈为 RGB-D 球面拟合结果     半径 {det['radius'] * 1000:.0f} mm     前景遮挡估计 {det['foreground_occlusion']:.0%}",
        )

    try:
        for run, plant in runs:
            report = json.loads((OUT / run / "report.json").read_text())
            r = next(a for a in report["attempts"] if a["plant"] == plant)
            data = np.load(OUT / run / "replay.npz")
            plant = r["plant"]
            trace = np.load(OUT / run / "measurements.npz")[plant]
            page_bytes = acquisition(r["detection"], plant).tobytes()
            for _ in range(46):
                enc.stdin.write(page_bytes)
            compliant = report["controller"] == "compliant"
            for path in sorted(all_tools):
                path = str(path)
                for name in (
                    [""] if path.endswith("Carriage") else ["/Lower", "/Upper"] if "/Pad" in path else []
                ):
                    p = stage.GetPrimAtPath(path + name)
                    if p:
                        UsdGeom.Imageable(p).GetVisibilityAttr().Set(
                            "inherited" if compliant else "invisible"
                        )
            c = np.array(r["detection"]["center"])
            side = np.array(r["detection"]["eye"]) - c
            side[2] = 0
            side /= np.linalg.norm(side)
            lat = np.cross([0, 0, 1], side)
            neighbors = json.loads((OUT / run / "contacts.json").read_text())
            by_step = {int(v[0]): v[2:] for v in neighbors if v[1] == plant}
            series = data["poses"]
            tools = data["tools"]
            tissue = data["skin"]
            times = data["times"]
            names = data["paths"]
            ids = [(ops[str(path)], i) for i, path in enumerate(names) if str(path) in ops]
            skin_keys = data["soft_keys"]
            tool_paths = data["tool_paths"]
            target_key = next(
                k for k, m in records.items() if m.get("id") == r["target"] and m["kind"] == "Fruit"
            )
            idx = next(i for i, p in enumerate(names) if str(p).endswith("/" + target_key))
            for i, t in enumerate(times):
                for (transform, inv), j in ids:
                    transform.Set(world_pose(series[i, j]) * inv)
                for path, pose in zip(tool_paths, tools[i]):
                    if str(path) in toolops:
                        toolops[str(path)].Set(world_pose(pose))
                for k, shift in zip(skin_keys, tissue[i]):
                    if str(k) not in active:
                        continue
                    d = active[str(k)]
                    vertices = d["raw"] + (d["weights"] @ shift) @ d["inv_visual"]
                    d["drawable"].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices.astype("f")))
                current = series[i, idx, :3]
                center = c + 0.039 * side + np.array([0, 0, 0.005])
                center += (current - c) * (0.45 if r["success"] else 0.78)
                eye = center + 0.29 * side - 0.235 * lat + [0, 0, 0.125]
                if not r["success"] and r["detach"] and t >= r["detach"]["t"] + 0.09:
                    u = min(1.0, (t - r["detach"]["t"] - 0.09) / 0.35)
                    center = (1 - u) * center + u * (current + [0, 0, 0.010])
                    eye = (1 - u) * eye + u * (current + 0.39 * side - 0.17 * lat + [0, 0, 0.12])
                matrix = look(eye, center)
                op.Set(matrix)
                lp.Set(look(eye + [0, -0.08, 0.20], center))
                rep.orchestrator.step(rt_subframes=6 if i == 0 else 2, delta_time=0, pause_timeline=True)
                frame = np.asarray(rgb.get_data())
                if frame.shape[:2] != (720, 1280) or frame[::10, ::10, :3].std() < 7:
                    raise RuntimeError("Missing RTX frame")
                img = Image.fromarray(np.ascontiguousarray(frame[:, :, :3]))
                n = int(np.argmin(abs(trace[:, 0] - t)))
                a = trace[n]
                touch = any(
                    any(k.startswith("F_") for k in by_step.get(j, [])) for j in range(max(0, n - 5), n + 1)
                )
                status = "果柄已断" if r["detach"] and t >= r["detach"]["t"] else "果柄连接"
                if touch:
                    status += "  ·  接触邻果"
                surfaces = {
                    hit["shape"]
                    for hit in report["ground_contacts"]
                    if hit["key"] == target_key and hit["t"] <= t
                }
                for fragment, label in [
                    ("Coir_slab", "碰栽培基质"),
                    ("Drain_trough", "碰排水槽"),
                    ("Floor_", "已触地"),
                ]:
                    if any(fragment in path for path in surfaces):
                        status += "  ·  " + label
                if t > 3.5 and min(a[4:6]) < 0.1:
                    status += "  ·  双指未持果"
                caption = (
                    ("偏心低摩擦" if report["mu_scale"] < 1 else "限力腕部") if compliant else "直腕偏心"
                )
                caption += f"  {report['hz']} Hz  ·  起距 {r['standoff_m'] * 100:.1f} cm"
                overlay = ImageDraw.Draw(img, "RGBA")
                overlay.rounded_rectangle((20, 18, 294, 64), 9, fill=(10, 22, 24, 210))
                overlay.text(
                    (30, 23), f"果心高度 {current[2] * 100:.1f} cm  ·  0.8×", font=body, fill="white"
                )
                local = matrix.GetInverse().Transform(vec(current))
                if local[2] < -0.008:
                    sx = 640 + (32 * 1280 / 36) * local[0] / -local[2]
                    sy = 360 - (32 * 1280 / 36) * local[1] / -local[2]
                    radius = (32 * 1280 / 36) * r["detection"]["radius"] / -local[2]
                    if 20 < sx < 1260 and 70 < sy < 600:
                        for angle in (0, 90, 180, 270):
                            overlay.arc(
                                (sx - radius, sy - radius, sx + radius, sy + radius),
                                angle - 9,
                                angle + 9,
                                fill=(255, 224, 125, 195),
                                width=2,
                            )
                band(
                    img,
                    f"{caption}   ·   {status}",
                    f"{r['target']}     {t - trace[0, 0]:.2f} s     左指接触 {a[4]:.1f} N    右指 {a[5]:.1f} N     指令 {report['grip_N']:.0f} N/侧    偏心 {report['offset_m'] * 1000:.0f} mm",
                )
                if abs(t - 2.2) < 0.006:
                    img.save(OUT / (run + "_frame.jpg"), quality=93)
                enc.stdin.write(img.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
        os.replace(tmp, movie)
    finally:
        if enc.poll() is None:
            enc.kill()
            enc.wait()
        rgb.detach([product])
        product.destroy()
    print("Saved", movie, flush=True)


try:
    film()
except Exception:
    import traceback, sys

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close()
