"""Compare known world loads to local tension on oblique, horizontal and vertical pedicels."""

import json, sys, os, traceback
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
ROOT = Path(__file__).resolve().parent


def run():
    import torch
    import numpy as np
    from pxr import Gf, UsdGeom as G, UsdPhysics as P, PhysxSchema as X
    from harvest_context import harvest_config, HarvestContext
    from canopy_fracture import CanopyFracture
    from stem_response import configure_joint

    sim = HarvestContext(harvest_config(gravity=(0.0, 0.0, 0.0)))
    stage = sim.stage
    ctx = "/World/Probe"
    records = {}
    values = {}
    inputs = {}
    axes = [[1, 0, 0], [0, 0, 1], [1, 2, 3]]
    for i, axis in enumerate(axes):
        n = np.array(axis, dtype=float)
        n /= np.linalg.norm(n)
        y = np.cross(n, [0.0, 1.0, 0.0])
        y /= np.linalg.norm(y)
        for j, (tension, shear) in enumerate(
            ((6.0, 0.0), (-6.0, 0.0), (0.0, 6.0), (4.0, 6.0))
        ):
            k = f"S{i}{j}"
            origin = np.array([i, j, 0.2])
            for kind, prefix in (("Fruit", "F_"), ("Truss", "T_")):
                b = G.Sphere.Define(stage, ctx + "/Sim" + kind + "/" + prefix + k)
                b.CreateRadiusAttr(0.032)
                b.AddTranslateOp().Set(Gf.Vec3d(*origin))
                P.RigidBodyAPI.Apply(b.GetPrim())
                P.MassAPI.Apply(b.GetPrim()).CreateMassAttr(0.17)
                X.PhysxRigidBodyAPI.Apply(b.GetPrim()).CreateSleepThresholdAttr(0.0)
                if kind == "Truss":
                    mount = P.FixedJoint.Define(stage, ctx + "/Fixtures/Mount_" + k)
                    mount.CreateBody1Rel().SetTargets([b.GetPath()])
                    mount.CreateLocalPos0Attr(Gf.Vec3f(*origin))
                    mount.CreateLocalPos1Attr(Gf.Vec3f(0))
                records[prefix + k] = dict(center=origin.tolist(), maturity="Red")
            records["P_" + k] = dict(
                parent="T_" + k, az=origin, line=[origin, origin + 0.01 * n]
            )
            values["P_" + k] = dict(
                dead_load_target_deg=[0, 0, 0],
                stiffness_Nm_rad=0.1,
                break_force_N=47.085,
                break_torque_Nm=0.11,
            )
            J = P.Joint.Define(stage, ctx + "/Joints/AZ_" + k)
            J.CreateBody0Rel().SetTargets([ctx + "/SimFruit/F_" + k])
            J.CreateBody1Rel().SetTargets([ctx + "/SimTruss/T_" + k])
            J.CreateLocalPos0Attr(Gf.Vec3f(0))
            J.CreateLocalPos1Attr(Gf.Vec3f(0))
            J.CreateCollisionEnabledAttr(False)
            J.CreateBreakForceAttr(47.085)
            for ax in ("rotX", "rotY", "rotZ"):
                P.DriveAPI.Apply(J.GetPrim(), ax).CreateStiffnessAttr(0.01)
            configure_joint(J.GetPrim(), n, [0, 0, 0])
            inputs[k] = (n * tension + y * shear, tension, shear)
    sim.reset()
    fruits = sim.physics_sim_view.create_rigid_body_view(ctx + "/SimFruit/*")
    truss = sim.physics_sim_view.create_rigid_body_view(ctx + "/SimTruss/*")
    support_rest = truss.get_transforms().clone()
    reporter = CanopyFracture(stage, ctx, fruits, truss, records, values)
    keys = [p.rsplit("F_", 1)[-1] for p in fruits.prim_paths]
    applied = torch.tensor(
        np.asarray([inputs[k][0] for k in keys]), dtype=torch.float32
    )
    observations = []
    for _ in range(240):
        fruits.apply_forces(applied * min(1.0, (_ + 1) / 80), reporter.rows, True)
        sim.step(render=False)
        assert torch.max(torch.abs(truss.get_transforms() - support_rest)) < 1e-5
        changed = reporter.update()
        assert not changed, (_, changed, reporter.failure)
        observations.append(reporter.last_tension.numpy().copy())
    estimates = np.mean(observations[-40:], axis=0)
    out = {
        k: dict(
            axial_command_N=inputs[k][1],
            transverse_command_N=inputs[k][2],
            reported_tension_N=float(measured),
        )
        for k, measured in zip(keys, estimates)
    }
    (Path(os.environ["LINKBOT_RESULTS"]) / "stem_direction.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    for r in out.values():
        assert abs(r["reported_tension_N"] - max(0, r["axial_command_N"])) < 0.1, r


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
