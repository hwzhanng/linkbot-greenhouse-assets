"""Instrumented two-finger compression of seven equal-sized fruit contact shells."""

import argparse
import json
from pathlib import Path
from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--load",type=float,default=20.)
parser.add_argument("--output",type=Path,default=HERE/"results/harvest/calibration")
parser.add_argument("--hz", type=int, default=240)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
import torch
from scipy.spatial import ConvexHull
from isaaclab.sim import SimulationContext, SimulationCfg
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P
from soft_fruit import assembly, DIRECTIONS, CONFIG, STIFFNESS
from fruit_elasticity import author_contacts


def run():
    if args.hz < 120:
        raise ValueError("Use 120 Hz or above")
    hz = args.hz
    dt = 1 / hz
    cfg = SimulationCfg(dt=dt, gravity=(0.0, 0.0, 0.0), device=args.device)
    cfg.physx.enable_external_forces_every_iteration = True
    sim = SimulationContext(cfg)
    stage = sim.stage
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    radius = CONFIG["fixture_diameter_m"] / 2
    thick = 0.008
    start_x = radius + thick / 2 + 0.00030
    reference_force = CONFIG["reference_force_N"]
    phi = np.arange(96) * 2 * np.pi / 96
    z = np.linspace(-1, 1, 49)[1:-1]
    samples = np.array(
        [(np.sqrt(1 - h * h) * np.cos(a), np.sqrt(1 - h * h) * np.sin(a), h) for h in z for a in phi]
        + [(0, 0, -1), (0, 0, 1)]
    )
    points = samples * radius
    faces = ConvexHull(points).simplices
    names = list(STIFFNESS)
    cases = []
    pad_mass = 0.05
    params = json.loads((HERE / "canopy_parameters.json").read_text())
    for i, name in enumerate(names):
        for fast in (False, True):
            root = f"/World/Case{i}{'B' if fast else 'A'}"
            center = np.array([0.0, (2 * i + fast) * 0.15, 0.3])
            core = UsdGeom.Xform.Define(stage, root + "/Fruit")
            core.AddTranslateOp().Set(Gf.Vec3d(*center))
            prim = core.GetPrim()
            P.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
            mass = 4 * np.pi / 3 * radius**3 * params["fruit_density_kg_m3"][name]
            api = P.MassAPI.Apply(prim)
            api.CreateMassAttr(mass)
            api.CreateCenterOfMassAttr(Gf.Vec3f(0))
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(float(0.4 * mass * radius**2)))
            if fast:
                sphere = UsdGeom.Sphere.Define(stage, root + "/Fruit/Skin")
                sphere.CreateRadiusAttr(radius)
                P.CollisionAPI.Apply(sphere.GetPrim())
                ca = PhysxSchema.PhysxCollisionAPI.Apply(sphere.GetPrim())
                ca.CreateContactOffsetAttr(0.0001)
                ca.CreateRestOffsetAttr(0.0)
                author_contacts(stage, root, [([sphere.GetPath()], name)], params)
            else:
                assembly(stage, root + "/Tissue", prim, center, points, faces, name)
            for side, sign in (("Left", -1), ("Right", 1)):
                pad = UsdGeom.Cube.Define(stage, root + "/" + side)
                pad.CreateSizeAttr(1.0)
                pad.AddTranslateOp().Set(Gf.Vec3d(sign * start_x, center[1], center[2]))
                pad.AddScaleOp().Set(Gf.Vec3f(thick, 0.11, 0.11))
                p = pad.GetPrim()
                P.CollisionAPI.Apply(p)
                P.RigidBodyAPI.Apply(p)
                P.MassAPI.Apply(p).CreateMassAttr(pad_mass)
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
                body = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
                body.CreateLockedPosAxisAttr(6)
                body.CreateLockedRotAxisAttr(7)
                body.CreateLinearDampingAttr(0.0)
                body.CreateSleepThresholdAttr(0.0)
                body.CreateSolverPositionIterationCountAttr(192)
                body.CreateSolverVelocityIterationCountAttr(0)
                col = PhysxSchema.PhysxCollisionAPI.Apply(p)
                col.CreateContactOffsetAttr(0.0001)
                col.CreateRestOffsetAttr(0.0)
            cases.append((root, name, fast))
    sim.reset()
    sv = sim.physics_sim_view
    banks = []
    for side in ("Left", "Right"):
        v = sv.create_rigid_body_view("/World/Case*/" + side)
        c = sv.create_rigid_contact_view("/World/Case*/" + side)
        order = [v.prim_paths.index(root + "/" + side) for root, _, _ in cases]
        co = [c.sensor_paths.index(root + "/" + side) for root, _, _ in cases]
        banks.append((v, c, order, co))
    patchview = sv.create_rigid_body_view("/World/Case*/Tissue/Patch*")
    ind = [
        [patchview.prim_paths.index(root + f"/Tissue/Patch{j:02d}") for j in range(26)]
        for root, _, fast in cases
        if not fast
    ]
    unloaded = patchview.get_transforms()[ind, :3].cpu().numpy().copy()
    lo = np.argmin(DIRECTIONS[:, 0])
    hi = np.argmax(DIRECTIONS[:, 0])
    trace = []
    poses = []
    stored_steps = []
    ids = torch.arange(len(cases), dtype=torch.int32, device=args.device)
    f = torch.zeros((len(cases), 3), device=args.device)
    for step in range(2 * hz):
        t = step * dt
        load = np.interp(
            t, [0, 0.45, 0.90, 1.19, 1.50, 1.68, 2], [0, reference_force, reference_force, args.load, args.load, -0.15, -0.15]
        )
        for (v, c, order, co), sign in zip(banks, [1, -1]):
            f[:, 0] = float(load) * sign - 4 * v.get_velocities()[:, 0]
            v.apply_forces(f, ids, True)
        sim.step(render=False)
        lr = []
        forces = []
        for v, c, order, co in banks:
            lr.append(v.get_transforms()[order, 0].cpu().numpy())
            forces.append(np.abs(c.get_net_contact_forces(dt)[co, 0].cpu().numpy()))
        patches = patchview.get_transforms()[ind, :3].cpu().numpy() - unloaded
        gap = lr[1] - lr[0] - thick
        skin = np.full(len(cases), np.nan)
        skin[::2] = (patches[:, lo, 0] - patches[:, hi, 0]) * 1000
        trace.append(
            np.stack(
                (np.full(len(cases), t), np.full(len(cases), load), *forces, (2 * radius - gap) * 1000, skin),
                axis=1,
            )
        )
        if step % max(1, hz // 40) == 0:
            stored_steps.append(step)
            poses.append(patches)
    trace = np.asarray(trace)
    results = []
    for i, (_, name, fast) in enumerate(cases):

        def window(a, b):
            block = trace[(trace[:, i, 0] >= a) & (trace[:, i, 0] < b), i]
            return dict(
                left_N=float(block[:, 2].mean()),
                right_N=float(block[:, 3].mean()),
                closure_mm=float(block[:, 4].mean()),
                surface_compression_mm=None if fast else float(block[:, 5].mean()),
            )

        ref = window(0.68, 0.89)
        high = window(1.31, 1.49)
        residual = None if fast else float(np.max(abs(trace[-8:, i, 5])))
        results.append(
            dict(
                maturity=name,
                mode="compliant" if fast else "moving_surface",
                target_N_mm=STIFFNESS[name],
                reference=ref,
                high_load=high,
                unloaded_residual_mm=residual,
            )
        )
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    tag = f"grip_{args.device.replace(':', '')}_{hz}hz"
    np.savez_compressed(
        out / (tag + ".npz"),
        trace=trace,
        patch_offsets=poses,
        steps=stored_steps,
        directions=DIRECTIONS,
        hz=hz,
    )
    errors = []
    by_mode = {"moving_surface": [], "compliant": []}
    for item in results:
        moving = item["mode"] == "moving_surface"
        for field, expected_force in (("reference", reference_force), ("high_load", args.load)):
            observed = item[field]
            for side in ("left_N", "right_N"):
                if abs(observed[side] - expected_force) > 0.03 * expected_force:
                    errors.append((item["maturity"], field, side))
            expected = expected_force / item["target_N_mm"]
            if moving and expected_force>reference_force:
                upper=CONFIG["high_load_N"]; k20=CONFIG["high_plate_stiffness_N_mm"][item["maturity"]]
                u=(expected_force-reference_force)/(upper-reference_force)
                expected=(1-u)*reference_force/item["target_N_mm"]+u*upper/k20
            displacement = observed["surface_compression_mm" if moving else "closure_mm"]
            if not np.isclose(displacement, expected, rtol=0.03, atol=0.002):
                errors.append((item["maturity"], field, "compression"))
            if abs(observed["closure_mm"] - expected) > max(0.045, 0.10 * expected):
                errors.append((item["maturity"], field, "jaw closure"))
            if field == "reference":
                by_mode[item["mode"]].append(displacement)
        if moving and item["unloaded_residual_mm"] > 0.005:
            errors.append((item["maturity"], "unload", "residual"))
    if any(not np.all(np.diff(seq) > 0) for seq in by_mode.values()):
        errors.append("maturity order")
    report = dict(
        hz=hz,
        device=args.device,
        diameter_mm=radius * 2000,
        reference_force_N=reference_force,high_load_N=args.load,
        pass_all=not errors,
        failed_checks=errors,
        samples=results,
    )
    (out / (tag + ".json")).write_text(json.dumps(report, indent=2))
    print(f"Compression {tag}: {len(results)} cases, failures {errors}", flush=True)
    if errors:
        raise RuntimeError("Compression validation failed")


try:
    run()
except Exception:
    import traceback, os, sys

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
