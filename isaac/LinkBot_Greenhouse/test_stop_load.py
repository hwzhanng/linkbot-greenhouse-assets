"""Measure drive preload against an independent load cell just inside the R2 upper stop."""

import json
import os
import sys
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from pxr import Gf, PhysxSchema as X, UsdGeom as G, UsdPhysics as P
    from harvest_context import HarvestContext, harvest_config

    sim = HarvestContext(harvest_config(gravity=(0.0, 0.0, 0.0)))
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    spec = json.loads((HERE / "robot/parameters.json").read_text())["joints"][
        "R2_Joint"
    ]
    upper = spec["upper_rad"]
    requested = upper + 0.08222
    lever = 0.15
    height = 0.50
    radius = 0.01
    for i, case in enumerate(("unclamped", "clamped")):
        root = f"/World/R{i}"
        P.ArticulationRootAPI.Apply(G.Xform.Define(stage, root).GetPrim())
        for name in ("Fixed", "Rotor"):
            body = G.Xform.Define(stage, root + "/" + name)
            body.AddTranslateOp().Set(Gf.Vec3d(0.0, float(i), height))
            P.RigidBodyAPI.Apply(body.GetPrim())
            mass = P.MassAPI.Apply(body.GetPrim())
            mass.CreateMassAttr(0.2)
            mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.08))
        mount = P.FixedJoint.Define(stage, root + "/Mount")
        mount.CreateBody1Rel().SetTargets([root + "/Fixed"])
        mount.CreateLocalPos0Attr(Gf.Vec3f(0.0, float(i), height))
        axis = P.RevoluteJoint.Define(stage, root + "/R2")
        axis.CreateAxisAttr("Y")
        axis.CreateBody0Rel().SetTargets([root + "/Fixed"])
        axis.CreateBody1Rel().SetTargets([root + "/Rotor"])
        axis.CreateLowerLimitAttr(float(np.rad2deg(spec["lower_rad"])))
        axis.CreateUpperLimitAttr(float(np.rad2deg(upper)))
        drive = P.DriveAPI.Apply(axis.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(float(np.deg2rad(spec["stiffness_nm_rad"])))
        drive.CreateDampingAttr(float(np.deg2rad(spec["drive_damping_nm_s_rad"])))
        drive.CreateMaxForceAttr(spec["effort_limit_nm"])
        tip = G.Sphere.Define(stage, root + "/Rotor/Probe")
        tip.CreateRadiusAttr(radius)
        tip.AddTranslateOp().Set(Gf.Vec3d(lever, 0.0, 0.0))
        P.CollisionAPI.Apply(tip.GetPrim())
        contact = X.PhysxCollisionAPI.Apply(tip.GetPrim())
        contact.CreateRestOffsetAttr(0.0)
        contact.CreateContactOffsetAttr(0.00005)
        table = G.Cube.Define(stage, f"/World/Cell{i}")
        table.CreateSizeAttr(1.0)
        z = height - lever * np.sin(upper - 0.001) - radius
        table.AddTranslateOp().Set(Gf.Vec3d(lever, float(i), z - 0.01))
        table.AddScaleOp().Set(Gf.Vec3f(0.07, 0.07, 0.02))
        P.CollisionAPI.Apply(table.GetPrim())
        contact = X.PhysxCollisionAPI.Apply(table.GetPrim())
        contact.CreateRestOffsetAttr(0.0)
        contact.CreateContactOffsetAttr(0.00005)
        X.PhysxContactReportAPI.Apply(table.GetPrim()).CreateThresholdAttr(0.0)
    sim.reset()
    view = sim.physics_sim_view.create_articulation_view("/World/R*")
    sensor = sim.physics_sim_view.create_rigid_contact_view("/World/Cell*")
    ids = torch.arange(view.count, dtype=torch.int32)
    limits = view.get_dof_limits()
    torques = []
    angles = []
    for step in range(800):
        ramp = np.clip(step / 240, 0, 1)
        cmd = ramp * requested * torch.ones((2, 1))
        ci = view.prim_paths.index("/World/R1")
        cmd[ci] = cmd[ci].clamp(limits[ci, :, 0], limits[ci, :, 1])
        view.set_dof_position_targets(cmd, ids)
        sim.step(render=False)
        if step >= 600:
            angles.append(view.get_dof_positions()[:, 0].numpy().copy())
            torques.append(
                np.abs(sensor.get_net_contact_forces(1 / 960).numpy()[:, 2]) * lever
            )
    q = np.mean(angles, axis=0)
    meter = np.mean(torques, axis=0)
    out = {}
    for i, case in enumerate(("unclamped", "clamped")):
        index = view.prim_paths.index(f"/World/R{i}")
        sensor_index = sensor.sensor_paths.index(f"/World/Cell{i}")
        arm_torque = meter[sensor_index] * np.cos(q[index])
        target = upper if i else requested
        predicted = (target - q[index]) * spec["stiffness_nm_rad"]
        out[case] = dict(
            target_rad=target,
            actual_rad=float(q[index]),
            independent_stop_Nm=float(arm_torque),
            PD_expected_Nm=float(predicted),
        )
    (Path(os.environ["LINKBOT_RESULTS"]) / "stop_load.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    for row in out.values():
        assert abs(row["independent_stop_Nm"] - row["PD_expected_Nm"]) < 0.8, row
    assert (
        out["unclamped"]["independent_stop_Nm"] > 45
        and out["clamped"]["independent_stop_Nm"] < 1.2
    ), out


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
