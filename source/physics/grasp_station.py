"""Lift the authored TS-F021 fruit with two force-controlled pads and record contact and skin motion."""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--pad-material",choices=["DragonSkin30","SmoothRubber"],default="DragonSkin30")
parser.add_argument("--offset-y",type=float,default=0.)
parser.add_argument("--output",type=Path,default=HERE/"results/elasticity")
parser.add_argument("--hz", type=int, default=480)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
import torch
from isaaclab.sim import SimulationCfg, SimulationContext
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
from soft_fruit import activate_fruits, FruitSurface


def run():
    dt = 1 / args.hz
    config = SimulationCfg(dt=dt, device=args.device)
    config.physx.enable_external_forces_every_iteration = True
    sim = SimulationContext(config)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    base = "/World/Asset"
    UsdGeom.Xform.Define(stage, base)
    # Reference the parent layer as well so all maturity material bindings resolve.
    stage.GetPrimAtPath(base).GetReferences().AddReference(str(HERE / "scenes/greenhouse.usda"))
    stage.GetPrimAtPath(base + "/Context").SetActive(False)
    from workshop_floor import add_workshop_floor
    add_workshop_floor(stage)
    active = activate_fruits(stage, base, ["TS-F021"])
    data = active["TS_F021"]
    size = np.array([0.010, 0.045, 0.036])
    from fruit_contact import finger_material,individual
    mat=finger_material(stage,"/World/PadMaterial",args.pad_material)
    mu_s,mu_k=individual(data["maturity"],"TS-F021").pair(args.pad_material)
    mass = 0.25
    for i, sign in enumerate((-1, 1)):
        pad = UsdGeom.Cube.Define(stage, f"/World/Fingers/Pad{i}")
        pad.CreateSizeAttr(1.0)
        pad.AddTranslateOp().Set(Gf.Vec3d(*map(float, data["origin"] + [0.12 * sign, 0, 0.08])))
        pad.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        prim = pad.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        api.CreateLockedRotAxisAttr(7)
        api.CreateLockedPosAxisAttr(2)
        api.CreateDisableGravityAttr(True)
        api.CreateLinearDampingAttr(0.0)
        api.CreateSolverPositionIterationCountAttr(192)
        api.CreateSolverVelocityIterationCountAttr(0)
        coll = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        coll.CreateContactOffsetAttr(0.0001)
        coll.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    sim.reset()
    sv = sim.physics_sim_view
    surface = FruitSurface(sv, active)
    cores = sv.create_rigid_body_view(base + "/Station/Fruit/*")
    body_id = cores.prim_paths.index(data["rigid_path"])
    pads = sv.create_rigid_body_view("/World/Fingers/Pad*")
    touch = [
        sv.create_rigid_contact_view(path, data["paths"], max_contact_data_count=256)
        for path in pads.prim_paths
    ]
    assert pads.count == 2 and all(view.filter_count == 26 for view in touch)
    for _ in range(args.hz):
        sim.step(render=False)
    center = cores.get_transforms()[body_id, :3]
    poses = pads.get_transforms().clone()
    signs = torch.tensor([-1.0, 1.0], device=args.device)
    poses[:, :3] = center
    poses[:,1] += args.offset_y
    poses[:, 0] += signs * 0.061
    ix = torch.arange(2, dtype=torch.int32, device=args.device)
    pads.set_transforms(poses.contiguous(), ix)
    open_x = poses[:, 0].clone() + signs * 0.045
    z0 = float(center[2])
    force = torch.zeros((2, 3), device=args.device)
    trace = []
    skin = []
    table = []
    fingers = []
    for step in range(int(4.5 * args.hz)):
        t = step * dt
        load = float(np.interp(t, [0, 0.9, 3.6, 3.90, 4.5], [0, 12, 12, 0, 0]))
        lift = float(np.interp(t, [0, 1.0, 1.85, 2.6, 3.45, 4.5], [0, 0, 0.075, 0.075, 0, 0]))
        pose = pads.get_transforms()
        vel = pads.get_velocities()
        if t < 3.9:
            force[:, 0] = -signs * load - 8 * vel[:, 0]
        else:
            force[:, 0] = 500 * (open_x - pose[:, 0]) - 15 * vel[:, 0]
        force[:, 2] = 5000 * (z0 + lift - pose[:, 2]) - 50 * vel[:, 2]
        pads.apply_forces(force, ix, True)
        sim.step(render=False)
        core = cores.get_transforms()
        current = pads.get_transforms()
        contact = torch.cat([view.get_contact_force_matrix(dt).sum(dim=1) for view in touch])
        delta = next(surface.offsets())[1]
        if not np.isfinite(delta).all():
            raise RuntimeError("Nonfinite fruit surface")
        trace.append(
            [
                t,
                load,
                lift,
                float(core[body_id, 2]) - z0,
                *contact[:, 0].abs().cpu().tolist(),
                float(np.linalg.norm(delta, axis=1).max()),
                *current[:, 2].cpu().tolist(),
            ]
        )
        if step % max(1, args.hz // 60) == 0:
            skin.append(delta.copy())
            table.append(core.cpu().numpy().copy())
            fingers.append(current.cpu().numpy().copy())
    a = np.asarray(trace)
    held = a[(a[:, 0] >= 2.0) & (a[:, 0] <= 2.55)]
    released = a[a[:, 0] >= 4.35]
    mass = float(data["total_mass"])
    report = dict(
        fruit="TS-F021",
        maturity=data["maturity"],
        mass_kg=mass,
        hz=args.hz,
        offset_y_m=args.offset_y, final_z_m=float(core[body_id,2]),
        num_station_fruit=cores.count,
        pad_static_friction=mu_s,pad_material=args.pad_material,
        pad_dynamic_friction=mu_k,
        mean_normal_force_per_pad_N=held[:, 4:6].mean(axis=0).tolist(),
        minimum_held_lift_m=float(held[:, 3].min()),
        mean_held_lift_m=float(held[:, 3].mean()),
        hold_window_s=[2.0, 2.55],
        max_patch_displacement_while_held_mm=float(1000 * held[:, 6].max()),
        final_height_change_m=float(released[:, 3].mean()),
        final_normal_force_per_pad_N=released[:, 4:6].mean(0).tolist(),
    )
    report["pass"] = bool(
        np.isfinite(a).all()
        and held[:, 3].min() > 0.055
        and np.all((held[:, 4:6].mean(0) > 8) & (held[:, 4:6].mean(0) < 16))
        and abs(report["final_height_change_m"]) < 0.015
        and released[:, 4:6].max() < 0.1
    )
    out = args.output
    out.mkdir(exist_ok=True,parents=True)
    tag = f"station_grasp_{args.hz}hz"
    (out / (tag + ".json")).write_text(json.dumps(report, indent=2))
    np.savez_compressed(
        out / (tag + ".npz"),
        trace=a,
        skin=skin,
        table=table,
        pads=fingers,
        pad_size=size,
        keys=[p.split("/")[-1] for p in cores.prim_paths],
        fps=args.hz / max(1, args.hz // 60),
        hz=args.hz,
        offset_y_m=args.offset_y, final_z_m=float(core[body_id,2]),
    )
    print(json.dumps(report), flush=True)
    if not report["pass"]:
        raise RuntimeError("Physical grip/lift/release did not meet acceptance criteria")


try:
    run()
except Exception:
    import os, sys, traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
