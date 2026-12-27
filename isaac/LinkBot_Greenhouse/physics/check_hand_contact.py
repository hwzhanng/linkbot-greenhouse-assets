"""Isaac Lab load cells for authored fruit shells and material-pair sliding friction."""

import argparse
from pathlib import Path
import json
import os
from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument(
    "--record-red",
    action="store_true",
    help="Save a red-fruit round-tip trajectory for RTX playback.",
)
parser.add_argument("--hz", type=int, default=960)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
import torch
from harvest_context import harvest_config, HarvestContext
from fruit_history import FruitHistory
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics as P, UsdShade
from fruit_contact import STIFFNESS, PADS, individual, bind_finger_pads

OUT = Path(os.environ.get("LINKBOT_RESULTS", HERE.parent / "runs/plates"))


def lab_body(prim, kg, locked):
    P.RigidBodyAPI.Apply(prim)
    P.MassAPI.Apply(prim).CreateMassAttr(kg)
    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    body.CreateLockedPosAxisAttr(locked)
    body.CreateLockedRotAxisAttr(7)
    body.CreateLinearDampingAttr(0.0)
    body.CreateSolverPositionIterationCountAttr(192)
    body.CreateSolverVelocityIterationCountAttr(0)
    body.CreateSleepThresholdAttr(0.0)
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)


def box(stage, path, center, dimensions):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    shape.AddScaleOp().Set(Gf.Vec3f(*dimensions))
    p = shape.GetPrim()
    P.CollisionAPI.Apply(p)
    ca = PhysxSchema.PhysxCollisionAPI.Apply(p)
    ca.CreateContactOffsetAttr(0.0001)
    ca.CreateRestOffsetAttr(0.0)
    return p


def rig(stage, out, sample, cell, angle, pitch, tip, yy):
    fid, key, group, maturity = sample
    g = UsdGeom.Xform.Define(stage, out + "/Stand")
    g.AddTranslateOp().Set(Gf.Vec3d(0.0, float(yy), 0.2))
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), angle) * Gf.Rotation(
        Gf.Vec3d(0, 1, 0), pitch
    )
    g.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    tissue = UsdGeom.Xform.Define(stage, out + "/Stand/Tissue")
    tissue.GetPrim().GetReferences().AddReference(
        str(cell), "/Greenhouse/SoftFruit/" + key
    )
    # Re-home only the external fixture anchor. All contact hulls, drives and materials come from the product.
    cpath = out + "/Core"
    core = UsdGeom.Sphere.Define(stage, cpath)
    core.CreateRadiusAttr(0.002)
    core.AddTranslateOp().Set(Gf.Vec3d(0.0, float(yy), 0.2))
    core.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    lab_body(core.GetPrim(), 1.0, 7)
    P.CollisionAPI.Apply(core.GetPrim())
    points = []
    for i in range(26):
        patch = out + f"/Stand/Tissue/Patch{i:02d}"
        spring = P.Joint.Get(stage, out + f"/Stand/Tissue/Spring{i:02d}")
        body = stage.GetPrimAtPath(patch)
        if i == 0:
            origin = np.array(body.GetAttribute("xformOp:translate").Get()) - np.array(
                spring.GetLocalPos0Attr().Get()
            )
            tissue.AddTranslateOp().Set(Gf.Vec3d(*(-origin)))
            cache = UsdGeom.XformCache()
        for prefix in ["Spring", "Capped"]:
            joint = P.Joint.Get(stage, out + f"/Stand/Tissue/{prefix}{i:02d}")
            joint.GetBody0Rel().SetTargets([cpath])
            joint.GetBody1Rel().SetTargets([patch])
        P.FilteredPairsAPI(body).GetFilteredPairsRel().SetTargets(
            [cpath] + [out + f"/Stand/Tissue/Patch{q:02d}" for q in range(i + 1, 26)]
        )
        collider = UsdGeom.Mesh.Get(stage, patch + "/Contact")
        raw = np.asarray(collider.GetPointsAttr().Get())
        mat = np.asarray(cache.GetLocalToWorldTransform(collider.GetPrim()))
        points.append(raw @ mat[:3, :3] + mat[3, :3])
    cloud = np.vstack(points)
    xmin, xmax = cloud[:, 0].min(), cloud[:, 0].max()
    for name, sign in [("Left", -1), ("Right", 1)]:
        surface = cloud[np.argmax(sign * cloud[:, 0])]
        if tip:
            radius = 0.008
            pad = UsdGeom.Sphere.Define(stage, out + "/" + name)
            pad.CreateRadiusAttr(radius)
            pos = surface + np.array([sign * (radius + 0.0002), 0, 0])
            pad.AddTranslateOp().Set(Gf.Vec3d(*pos))
            prim = pad.GetPrim()
            P.CollisionAPI.Apply(prim)
            ca = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            ca.CreateContactOffsetAttr(0.0001)
            ca.CreateRestOffsetAttr(0.0)
        else:
            prim = box(
                stage,
                out + "/" + name,
                [surface[0] + sign * 0.0042, yy, 0.2],
                [0.008, 0.19, 0.18],
            )
        lab_body(prim, 0.08, 6)
        bind_finger_pads(stage, [prim.GetPath()])
    P.FilteredPairsAPI.Apply(
        stage.GetPrimAtPath(out + "/Left")
    ).CreateFilteredPairsRel().SetTargets([out + "/Right"])
    return float(xmax - xmin)


def run():
    if args.device != "cpu":
        raise ValueError("This rig reads CPU contact and momentum histories")
    hz = args.hz
    dt = 1 / hz
    cfg = harvest_config(hz, gravity=(0.0, 0.0, 0.0))
    cfg.physx.enable_external_forces_every_iteration = True
    sim = HarvestContext(cfg)
    stage = sim.stage
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    cover = Sdf.Layer.FindOrOpen(str(HERE / "scenes/greenhouse_hand.usda"))
    folder = (HERE / "scenes" / cover.subLayerPaths[0]).parent
    records = json.loads((HERE / "build/canopy_organs.json").read_text())
    samples = [
        (v["id"], k, v["plant"], v["maturity"])
        for k, v in records.items()
        if v["kind"] == "Fruit"
    ]
    table = json.loads((HERE / "build/sorting.json").read_text())["bodies"]
    bench = []
    sled_cases = []
    for m in STIFFNESS:
        pop = sorted(
            [v for v in samples if v[3] == m], key=lambda v: individual(m, v[0]).k_low
        )
        for q in [0.10, 0.50, 0.90]:
            item = pop[round(q * (len(pop) - 1))]
            bench.append((item, 0, 0, False))
            if q == 0.5:
                bench.extend(
                    (item, a, p, False)
                    for a, p in [
                        (20, 0),
                        (35, 0),
                        (45, 0),
                        (65, 0),
                        (90, 0),
                        (17, 53),
                        (71, 26),
                    ]
                )
                bench.extend((item, a, p, True) for a, p in [(0, 0), (17, 53)])
        if m == "Red":
            pop.sort(key=lambda v: individual(m, v[0]).friction_factor)
            for q in [0.1, 0.5, 0.9]:
                for substrate in PADS:
                    for normal in (2.0, 10.0):
                        sled_cases.append(
                            (pop[round(q * (len(pop) - 1))], substrate, normal)
                        )
    for fid in ("TS-F001", "TS-F021"):
        bench.append(
            (
                (fid, fid.replace("-", "_"), "Station", table[fid]["maturity"]),
                0,
                0,
                False,
            )
        )
    if args.record_red:
        bench = [
            case
            for case in bench
            if case[0][0] == "R02-P03/T02.02" and case[1:] == (0, 0, True)
        ]
        assert len(bench) == 1
        sled_cases = sled_cases[:1]
    widths = []
    for i, (sample, angle, pitch, tip) in enumerate(bench):
        widths.append(
            rig(
                stage,
                f"/World/Test/B{i:03d}",
                sample,
                folder / (sample[2] + ".usdc"),
                angle,
                pitch,
                tip,
                i * 0.24,
            )
        )
    mass = 0.5
    for i, (sample, substrate, _) in enumerate(sled_cases):
        root = f"/World/Slide/S{i:03d}"
        base = box(stage, root + "/Flat", (0.4, i * 0.15, 1.0), (1.6, 0.1, 0.012))
        mat = UsdShade.Material.Define(stage, root + "/Skin")
        mat.GetPrim().GetReferences().AddReference(
            str(folder / (sample[2] + ".usdc")),
            "/Greenhouse/SoftFruit/" + sample[1] + "/Surface",
        )
        UsdShade.MaterialBindingAPI.Apply(base).Bind(mat, materialPurpose="physics")
        ball = UsdGeom.Sphere.Define(stage, root + "/Pad")
        ball.CreateRadiusAttr(0.014)
        ball.AddTranslateOp().Set(Gf.Vec3d(0.0, i * 0.15, 1.0201))
        prim = ball.GetPrim()
        P.CollisionAPI.Apply(prim)
        lab_body(prim, mass, 2)
        bind_finger_pads(stage, [prim.GetPath()], substrate)
    sim.reset()
    sv = sim.physics_sim_view
    cores = sv.create_rigid_body_view("/World/Test/B*/Core")
    fixture_keys = {}
    for i, ((_, key, _, maturity), *_) in enumerate(bench):
        fixture_keys[f"/World/Test/B{i:03d}/Core"] = key
        records.setdefault(key, {"maturity": maturity})
    history = FruitHistory(
        sim,
        "/World/Test",
        cores,
        records,
        fixture_keys=fixture_keys,
        fixture_patch_pattern="/World/Test/B*/Stand/Tissue/Patch*",
    )
    print(
        "Loaded actual fruit shells, material history and friction coupons", flush=True
    )
    thickness = np.array([0.016 if tip else 0.008 for _, _, _, tip in bench])
    widths = np.array(widths)
    ns = len(sled_cases)
    nb = len(bench)

    def bank(pattern, idx):
        b = sv.create_rigid_body_view(pattern)
        sensor = sv.create_rigid_contact_view(pattern)
        names = [p.split("/")[-2] for p in b.prim_paths]
        order = np.array([int(v[1:]) for v in names])
        contact_order = [sensor.sensor_paths.index(p) for p in b.prim_paths]
        if set(order) != set(range(idx)):
            raise RuntimeError("Missing fixture bodies")
        return b, sensor, order, contact_order

    jaws = [bank("/World/Test/B*/" + s, nb) for s in ("Left", "Right")]
    sled, sf, order, contact_order = bank("/World/Slide/S*/Pad", ns)
    ix = torch.arange(ns, dtype=torch.int32)
    jb = torch.arange(nb, dtype=torch.int32)
    normal = np.array([v[2] for v in sled_cases])[order]
    onset = np.zeros(ns, bool)
    first = np.full(ns, np.nan)
    first_t = np.full(ns, np.nan)
    reaction = []
    trace = []
    slip = []
    rest_x = None
    frames = []
    pads = []
    ticks = []
    if args.record_red:
        patchbank = sv.create_rigid_body_view("/World/Test/B000/Stand/Tissue/Patch*")
        order_patches = np.argsort(patchbank.prim_paths)
        corebank = sv.create_rigid_body_view("/World/Test/B000/Core")
    for n in range(round(4.45 * hz)):
        t = n * dt
        force = float(
            np.interp(
                t,
                [
                    0,
                    0.14,
                    0.35,
                    0.50,
                    0.75,
                    0.85,
                    1.20,
                    1.60,
                    2.05,
                    2.45,
                    2.80,
                    3.23,
                    3.62,
                    3.85,
                    4.45,
                ],
                [
                    0,
                    0.20,
                    0.20,
                    0.65,
                    0.65,
                    0.65,
                    2.45,
                    2.45,
                    10.0,
                    10.0,
                    20.0,
                    20.0,
                    2.45,
                    0.0,
                    -0.12,
                ],
            )
        )
        previous = []
        for sign, (body, _, _, _) in zip((1, -1), jaws):
            velocity = body.get_velocities()[:, 0].clone()
            f = torch.zeros((nb, 3))
            f[:, 0] = sign * force - 4 * velocity
            previous.append((velocity, f[:, 0].clone()))
            body.apply_forces(f, jb, True)
        if n == round(0.45 * hz):
            rest_x = sled.get_transforms()[:, 0].numpy().copy()
        ratio = max(0.0, t - 0.45) * 0.90
        f = np.zeros((ns, 3), np.float32)
        f[:, 2] = -normal * min(1.0, t / 0.20)
        f[:, 0] = np.where(onset, 0.0, normal * ratio)
        was_sliding = onset.copy()
        if onset.any():
            v = sled.get_velocities().clone()
            v[onset, 0] = 0.09
            sled.set_velocities(
                v, torch.tensor(np.flatnonzero(onset), dtype=torch.int32)
            )
        sled.apply_forces(torch.from_numpy(f), ix, True)
        history.step(dt)
        sim.step(render=False)
        sensors = [
            c.get_net_contact_forces(dt)[ci, 0].abs().numpy()[np.argsort(o)]
            for b, c, o, ci in jaws
        ]
        total = []
        for (body, _, idx, _), (vel, applied) in zip(jaws, previous):
            impulse = 0.08 * (body.get_velocities()[:, 0] - vel) / dt - applied
            total.append(impulse.abs().numpy()[np.argsort(idx)])
        x = [b.get_transforms()[:, 0].numpy()[np.argsort(o)] for b, _, o, _ in jaws]
        closure = (widths - (x[1] - x[0] - thickness)) * 1000
        trace.append(
            np.stack(
                [np.full(nb, t), np.full(nb, force), closure, *sensors, *total], axis=1
            )
        )
        if args.record_red and n % max(1, round(hz / 48)) == 0:
            core = corebank.get_transforms()[0, :3].numpy()
            pose = patchbank.get_transforms().numpy()[order_patches].copy()
            pose[:, :3] -= core
            frames.append(pose)
            pads.append(
                np.array(
                    [
                        b.get_transforms()[0, :3].numpy().copy() - core
                        for b, _, _, _ in jaws
                    ]
                )
            )
            ticks.append(n)
        normal_read = np.abs(sf.get_net_contact_forces(dt)[contact_order, 2].numpy())
        pos = sled.get_transforms()[:, 0].numpy()
        vx = sled.get_velocities()[:, 0].numpy()
        if t > 0.45:
            new = (~onset) & (pos - rest_x > 0.00006) & (vx > 0.002)
            first[new] = f[new, 0] / normal_read[new]
            first_t[new] = t
            onset |= new
        tangential = mass * (0.09 - vx) / dt
        use = was_sliding & (t - first_t > 0.12) & (t - first_t < 0.46)
        reaction.append(
            np.where(use, tangential / np.maximum(normal_read, 1.0e-5), np.nan)
        )
        slip.append(
            np.stack(
                [
                    np.full(ns, t),
                    pos,
                    vx,
                    normal_read,
                    f[:, 0],
                    tangential,
                    was_sliding,
                ],
                axis=1,
            )
        )
    trace = np.array(trace)
    compression = []
    for i, (sample, angle, pitch, tip) in enumerate(bench):
        fid, key, site, m = sample
        prop = individual(m, fid)
        row = dict(
            id=fid,
            site=site,
            stage=m,
            angle_deg=angle,
            pitch_deg=pitch,
            pad_shape="round_16mm" if tip else "platen",
            unloaded_width_mm=widths[i] * 1000,
            k2p45=prop.k_low,
            k20=prop.k_high,
        )

        # The zero-load diameter is extrapolated from two measured light preloads.
        # This removes the gap between the authored hull and the cooked collision surface.
        def at(a, b):
            return trace[(trace[:, i, 0] >= a) & (trace[:, i, 0] < b), i, 2].mean()

        elastic_zero = (0.65 * at(0.25, 0.34) - 0.20 * at(0.62, 0.74)) / 0.45
        row["mesh_to_contact_zero_mm"] = float(elastic_zero)
        for load, start, end in [
            (2.45, 1.43, 1.59),
            (10.0, 2.30, 2.44),
            (20.0, 3.08, 3.22),
        ]:
            window = trace[(trace[:, i, 0] >= start) & (trace[:, i, 0] < end), i]
            row[f"at_{load:g}N"] = dict(
                closure_mm=float(window[:, 2].mean() - elastic_zero),
                normal_x_left_N=float(window[:, 3].mean()),
                normal_x_right_N=float(window[:, 4].mean()),
                left_N=float(window[:, 5].mean()),
                right_N=float(window[:, 6].mean()),
            )
            result = row[f"at_{load:g}N"]
            if not (
                0 < result["closure_mm"] < 0.4 * row["unloaded_width_mm"]
                and min(result["normal_x_left_N"], result["normal_x_right_N"])
                > 0.55 * load
                and all(
                    abs(result[key] - load) < 0.05 * load
                    for key in ("left_N", "right_N")
                )
            ):
                raise ValueError(f"Invalid load-cell contact {row}")
        compression.append(row)
    if args.record_red:
        np.savez_compressed(
            OUT / "red_tip_motion.npz",
            patches=frames,
            pads=pads,
            ticks=ticks,
            trace=trace[:, 0],
            zero=compression[0]["mesh_to_contact_zero_mm"],
            fruit=bench[0][0][0],
            hz=hz,
            asset_version=folder.name,
        )
        print("Recorded red-fruit surface and pad poses", flush=True)
        return
    friction = []
    for i, (sample, substrate, load) in enumerate(sled_cases):
        j = list(order).index(i)
        fid, _, _, m = sample
        ms, mk = individual(m, fid).pair(substrate)
        dyn = np.asarray(reaction)[:, j]
        dyn = dyn[np.isfinite(dyn)]
        friction.append(
            dict(
                id=fid,
                substrate=substrate,
                normal_N=load,
                assigned_static=ms,
                assigned_kinetic=mk,
                onset_ratio=float(first[j]) if np.isfinite(first[j]) else None,
                sliding_ratio=float(dyn.mean()) if len(dyn) else None,
                sliding_samples=len(dyn),
            )
        )
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        hz=hz, asset_version=folder.name, compression=compression, friction=friction
    )
    (out / f"contact_{hz}hz.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    np.savez_compressed(
        out / f"contact_{hz}hz.npz",
        press=trace,
        slide=np.array(slip)[:, np.argsort(order)],
    )
    print(
        "Recorded",
        len(compression),
        "compression cases and",
        len(friction),
        "friction cases",
        flush=True,
    )


try:
    run()
except Exception:
    import sys, traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
