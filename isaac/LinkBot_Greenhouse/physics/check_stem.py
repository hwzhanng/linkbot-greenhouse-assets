"""Isolated load cells for seven maturities, seven mixed-mode angles and pure torsion."""

import argparse, json, os
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
p.set_defaults(device="cpu")
args = p.parse_args()
app = AppLauncher(args).app
import numpy as np, torch
from harvest_context import HarvestContext, harvest_config
from pxr import Gf, UsdGeom, UsdPhysics as P, PhysxSchema
from canopy_fracture import CanopyFracture
from stem_response import configure_joint, MODEL

HERE = Path(__file__).resolve().parent


def run():
    hz = int(os.environ.get("HARVEST_STEM_HZ", "960"))
    axial_scale = float(os.environ.get("HARVEST_STEM_SCALE", "1"))
    dt = 1 / hz
    c = harvest_config(hz, gravity=(0.0, 0.0, 0.0))
    c.physx.enable_external_forces_every_iteration = True
    sim = HarvestContext(c)
    s = sim.stage
    ctx = "/World/Check"
    records = {}
    values = {}
    designs = [
        (stage, angle)
        for stage in MODEL["maturity_factor"]
        for angle in [*MODEL["twist_degree"], None]
    ]
    for i, (stage, degrees) in enumerate(designs):
        key = str(i)
        loc = np.zeros(3)
        for role, prefix in (("Fruit", "F_"), ("Truss", "T_")):
            path = f"{ctx}/Sim{role}/{prefix}{key}"
            body = UsdGeom.Sphere.Define(s, path)
            body.AddTranslateOp().Set(Gf.Vec3d(*loc))
            body.CreateRadiusAttr(0.032)
            P.RigidBodyAPI.Apply(body.GetPrim()).CreateKinematicEnabledAttr(
                role == "Truss"
            )
            P.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.17)
            phys = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
            phys.CreateSolverPositionIterationCountAttr(96)
            phys.CreateSleepThresholdAttr(0.0)
            records[prefix + key] = {"center": loc.tolist(), "maturity": stage}
        az = loc.tolist()
        records["P_" + key] = dict(
            parent="T_" + key, az=az, line=[az, (loc + [0.01, 0, 0]).tolist()]
        )
        values["P_" + key] = dict(
            stiffness_Nm_rad=0.10,
            break_torque_Nm=0.114,
            break_force_N=47.085,
            dead_load_target_deg=[0, 0, 0],
        )
        j = P.Joint.Define(s, f"{ctx}/Joints/AZ_{key}")
        j.CreateBody0Rel().SetTargets([f"{ctx}/SimFruit/F_{key}"])
        j.CreateBody1Rel().SetTargets([f"{ctx}/SimTruss/T_{key}"])
        j.CreateLocalPos0Attr(Gf.Vec3f(0))
        j.CreateLocalPos1Attr(Gf.Vec3f(0))
        j.CreateCollisionEnabledAttr(False)
        j.CreateBreakForceAttr(47.085)
        for axis in ("rotX", "rotY", "rotZ"):
            drive = P.DriveAPI.Apply(j.GetPrim(), axis)
            drive.CreateStiffnessAttr(0.1 * np.pi / 180)
            drive.CreateDampingAttr(0.003 * np.pi / 180)
            lim = P.LimitAPI.Apply(j.GetPrim(), axis)
            lim.CreateLowAttr(-100)
            lim.CreateHighAttr(100)
        for axis in ("transX", "transY", "transZ"):
            lim = P.LimitAPI.Apply(j.GetPrim(), axis)
            lim.CreateLowAttr(1)
            lim.CreateHighAttr(-1)
        configure_joint(j.GetPrim(), [1.0, 0, 0], [0, 0, 0])
        P.DriveAPI(j.GetPrim(), "transX").GetStiffnessAttr().Set(
            MODEL["axial_stiffness_N_m"] * axial_scale
        )
    sim.reset()
    sv = sim.physics_sim_view
    fruit = sv.create_rigid_body_view(ctx + "/SimFruit/*")
    truss = sv.create_rigid_body_view(ctx + "/SimTruss/*")
    fracture = CanopyFracture(s, ctx, fruit, truss, records, values)
    count = len(designs)
    rows = torch.arange(count, dtype=torch.int32)
    order = [designs[int(v.split("_")[-1])] for v in fruit.prim_paths]
    pure = np.array([a is None for _, a in order])
    goals = np.deg2rad([a or 0 for _, a in order])
    torque_limits = np.array([MODEL["torsion_limit_Nm"][stage] for stage, _ in order])
    samples = []
    for n in range(21 * hz):
        t = n * dt
        u = np.clip(t / 2.8, 0.0, 1.0)
        wish = goals * u * u * (3 - 2 * u)
        vel = fruit.get_velocities().numpy()[:, 3]
        moment = np.clip(
            0.48 * (wish - fracture.twist.numpy()) - 0.012 * vel, -0.18, 0.18
        )
        moment[pure] = np.minimum(1.3 * torque_limits[pure], max(0, t - 0.10) * 0.003)
        torque = torch.zeros((count, 3))
        torque[:, 0] = torch.from_numpy(moment)
        force = torch.zeros_like(torque)
        cmd = max(0.0, (t - 3.3) * 5)
        force[~pure, 0] = cmd
        fruit.apply_forces_and_torques_at_position(force, torque, None, rows, True)
        sim.step(render=False)
        for name, _, _ in fracture.update():
            row = fracture.index[name]
            stage, angle = order[row]
            result = fracture.failure[name]
            if angle is None:
                reference_torque = torque_limits[row]
                passed = (
                    result["mechanism"] == "torsion"
                    and abs(moment[row] - reference_torque) < 0.004
                )
                sample = dict(
                    stage=stage,
                    mode="pure_torsion",
                    reference_torque_Nm=reference_torque,
                    applied_torque_Nm=moment[row],
                )
            else:
                reference = (
                    MODEL["tensile_N"][MODEL["twist_degree"].index(angle)]
                    * MODEL["maturity_factor"][stage]
                )
                # A deep-red specimen may fail in pure torsion before the pull is applied.
                if MODEL["torsion_reference_deg"][stage] <= angle:
                    passed = result["mechanism"] == "torsion" and cmd == 0
                else:
                    passed = (
                        result["mechanism"] == "twist_pull"
                        and abs(cmd - reference) < 0.7
                        and abs(result["relative_twist_deg"] - angle) < 9
                    )
                sample = dict(
                    stage=stage,
                    mode="twist_pull",
                    reference_angle=angle,
                    reference_force_N=reference,
                    applied_N=cmd,
                )
            samples.append(dict(**sample, **result, passed=bool(passed)))
        if len(samples) == count:
            break
    ok = len(samples) == count and all(x["passed"] for x in samples)
    report = dict(
        pass_all=ok,
        hz=hz,
        axial_N_m=float(fracture.axial_k[0]),
        total=count,
        specimens=samples,
    )
    (
        Path(os.environ.get("LINKBOT_RESULTS", HERE.parent / "results"))
        / ("stem.json" if axial_scale == 1 else f"stem_{axial_scale:g}.json")
    ).write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    if not ok:
        raise RuntimeError("Torsional load-cell check failed")


try:
    run()
except Exception:
    import traceback, sys

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
