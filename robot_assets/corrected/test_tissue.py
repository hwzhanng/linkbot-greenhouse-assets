"""Bilateral platen compression, relaxation, release and regrasp on seven real fruit assets."""

import json, sys, os, traceback
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from pxr import UsdGeom as G, UsdPhysics as P, PhysxSchema as X, Gf
    from harvest_context import HarvestContext, harvest_config
    from pinch import tissue
    from fruit_history import FruitHistory, TISSUE

    sim = HarvestContext(harvest_config())
    stage = sim.stage
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    scene = next(p for p in stage.Traverse() if p.IsA(P.Scene))
    P.Scene(scene).GetGravityMagnitudeAttr().Set(0)
    records = json.loads((HERE / "physics/build/canopy_organs.json").read_text())
    folder = next((HERE / "physics/scenes").glob("hand_contact_*/R01-P01.usdc")).parent
    keys = {}
    bounds = {}
    maturities = {}
    for i, m in enumerate(TISSUE):
        key, r = next(
            (k, r)
            for k, r in records.items()
            if r["kind"] == "Fruit"
            and r["maturity"] == m
            and (m != "Red" or r["id"] == "R02-P03/T02.02")
        )
        root = f"/World/Test/B{i}"
        center = np.array([0.0, i * 0.3, 0.2])
        cloud = tissue(stage, root, r, key, folder, center)
        keys[root + "/Core"] = key
        width = np.ptp(cloud[:, 0])
        for side, s in (("L", -1), ("R", 1)):
            path = root + "/" + side
            p = G.Cube.Define(stage, path)
            x = (cloud[:, 0].min() if s < 0 else cloud[:, 0].max()) + s * 0.011
            p.CreateSizeAttr(1.0)
            p.AddTranslateOp().Set(Gf.Vec3d(x, center[1], center[2]))
            p.AddScaleOp().Set(Gf.Vec3f(0.02, 0.14, 0.14))
            P.RigidBodyAPI.Apply(p.GetPrim()).CreateKinematicEnabledAttr(True)
            P.CollisionAPI.Apply(p.GetPrim())
            X.PhysxContactReportAPI.Apply(p.GetPrim()).CreateThresholdAttr(0)
            bounds[path] = (x, width, s)
        maturities[root] = m
    sim.reset()
    cores = sim.physics_sim_view.create_rigid_body_view("/World/Test/*/Core")
    history = FruitHistory(sim, "/World/Test", cores, records, fixture_keys=keys)
    views = [
        sim.physics_sim_view.create_rigid_body_view("/World/Test/*/" + s)
        for s in ("L", "R")
    ]
    sensors = [
        sim.physics_sim_view.create_rigid_contact_view("/World/Test/*/" + s)
        for s in ("L", "R")
    ]
    positions = [v.get_transforms().clone() for v in views]
    data = []
    initial = history.patches.get_transforms()[:, :3].clone()
    rows = torch.arange(7, dtype=torch.int32)

    def motion(t):
        # -1 mm of travel per side leaves an open gap after release.
        return np.interp(
            t,
            [0, 0.20, 0.55, 2.55, 2.85, 3.85, 4.2, 4.45],
            [-0.001, 0, 0.055, 0.055, -0.001, -0.001, 0.055, 0.055],
        )

    for step in range(round(4.45 * 960)):
        t = step / 960
        u = motion(t)
        for v, pose in zip(views, positions):
            for i, path in enumerate(v.prim_paths):
                x, w, s = bounds[path]
                shift = 0.001 + u * (w if u >= 0 else 1)
                pose[i, 0] = x - s * shift
            v.set_kinematic_targets(pose, rows)
        history.step(1 / 960)
        sim.step(render=False)
        if step % 8 == 0:
            force = [
                np.abs(x.get_net_contact_forces(1 / 960).numpy()[:, 0])[
                    np.argsort(x.sensor_paths)
                ]
                for x in sensors
            ]
            retreat = initial - history.patches.get_transforms()[:, :3]
            indent = (retreat * history.axis).sum(1)
            row = []
            for i, cp in enumerate(cores.prim_paths):
                ix = history.owner == i
                bank = int(cp.split("/")[-2][1:])
                row.append(
                    (
                        float(force[0][bank]),
                        float(force[1][bank]),
                        float(indent[ix].max() * 1000),
                        float(history.set_m[ix].max() * 1000),
                    )
                )
            data.append((t, row))
    times = np.array([t for t, r in data])
    a = np.array([r for t, r in data])
    np.savez_compressed(
        Path(os.environ["LINKBOT_RESULTS"]) / "tissue.npz",
        time=times,
        values=a,
        cores=cores.prim_paths,
    )
    out = {}
    for i, cp in enumerate(cores.prim_paths):
        v = a[:, i, :]

        def avg(lo, hi):
            return v[(times >= lo) & (times <= hi)].mean(0)

        early, late, released, repeated = (
            avg(0.57, 0.63),
            avg(2.45, 2.54),
            avg(3.75, 3.84),
            avg(4.22, 4.28),
        )
        out[maturities[cp.rsplit("/", 1)[0]]] = dict(
            key=keys[cp],
            initial_N=float(early[:2].mean()),
            dwell_N=float(late[:2].mean()),
            released_N=float(released[:2].mean()),
            residual_after_one_second_mm=float(released[2]),
            plastic_set_mm=float(released[3]),
            repeat_N=float(repeated[:2].mean()),
        )
    (Path(os.environ["LINKBOT_RESULTS"]) / "tissue.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    for row in out.values():
        assert 0 < row["dwell_N"] < row["initial_N"] and row["released_N"] < 0.02, row
    assert (
        out["Red"]["plastic_set_mm"] > 0
        and out["Red"]["residual_after_one_second_mm"] > 0
    )


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
