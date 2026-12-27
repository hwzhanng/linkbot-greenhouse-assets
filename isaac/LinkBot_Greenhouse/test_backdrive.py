"""Check the authored rotary friction law without a servo or gravitational load."""

from pathlib import Path
import json, os, sys, traceback
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from pxr import Gf, Usd, UsdGeom as G, UsdPhysics as P
    from harvest_context import harvest_config, HarvestContext

    sim = HarvestContext(harvest_config())
    stage = sim.stage
    P.Scene(
        next(p for p in stage.Traverse() if p.IsA(P.Scene))
    ).GetGravityMagnitudeAttr().Set(0)
    src = Usd.Stage.Open(str(HERE / "robot/LinkBot_Tomato.usdc"))
    names = ["R2_Joint", "right_hand_index_joint1"]
    tests = ["static", "breakaway", "slow", "fast", "reverse"]
    for i, name in enumerate(names):
        orig = src.GetPrimAtPath("/Robot/Joints/" + name)
        for j, case in enumerate(tests):
            root = f"/World/A{i}{j}"
            p = G.Xform.Define(stage, root).GetPrim()
            P.ArticulationRootAPI.Apply(p)
            for b in ("Fixed", "Rotor"):
                r = G.Xform.Define(stage, root + "/" + b)
                r.AddTranslateOp().Set(Gf.Vec3d(float(i), float(j), 0))
                P.RigidBodyAPI.Apply(r.GetPrim())
                m = P.MassAPI.Apply(r.GetPrim())
                m.CreateMassAttr(0.2)
                m.CreateDiagonalInertiaAttr(
                    Gf.Vec3f(*([0.08 if i == 0 else 0.0005] * 3))
                )
            weld = P.FixedJoint.Define(stage, root + "/Mount")
            weld.CreateBody1Rel().SetTargets([root + "/Fixed"])
            weld.CreateLocalPos0Attr(Gf.Vec3f(i, j, 0))
            jnt = P.RevoluteJoint.Define(stage, root + "/Axis")
            jnt.CreateAxisAttr("Z")
            jnt.CreateBody0Rel().SetTargets([root + "/Fixed"])
            jnt.CreateBody1Rel().SetTargets([root + "/Rotor"])
            dst = jnt.GetPrim()
            dst.AddAppliedSchema("PhysxJointAxisAPI:angular")
            for a in orig.GetAttributes():
                if a.GetName().startswith("physxJointAxis:angular:"):
                    dst.CreateAttribute(a.GetName(), a.GetTypeName()).Set(a.Get())
    sim.reset()
    v = sim.physics_sim_view.create_articulation_view("/World/A*")
    a = v.get_dof_friction_properties()[:, 0]
    inertia = v.get_generalized_mass_matrices()[:, 0, 0] + v.get_dof_armatures()[:, 0]
    ix = torch.arange(v.count, dtype=torch.int32)
    vel = torch.zeros((v.count, 1))
    eff = vel.clone()
    for i, p in enumerate(v.prim_paths):
        case = tests[int(p[-1])]
        if case == "static":
            eff[i] = 0.8 * a[i, 0]
        if case == "breakaway":
            eff[i] = 1.5 * a[i, 0]
        if case in ("slow", "fast", "reverse"):
            vel[i] = dict(slow=0.3, fast=0.8, reverse=-0.8)[case]
    v.set_dof_velocities(vel, ix)
    v.set_dof_actuation_forces(eff, ix)
    sim.step(render=False)
    after = v.get_dof_velocities()[:, 0]
    out = {}
    for i, p in enumerate(v.prim_paths):
        case = tests[int(p[-1])]
        name = names[int(p[-2])]
        tau = float(eff[i, 0] - inertia[i] * (after[i] - vel[i, 0]) * 960)
        out.setdefault(name, {})[case] = dict(
            v0=float(vel[i, 0]),
            v1=float(after[i]),
            resistance_Nm=tau,
            expected_sliding_Nm=float(
                torch.sign(vel[i, 0]) * (a[i, 1] + a[i, 2] * after[i].abs())
            ),
            applied_Nm=float(eff[i]),
        )
    (Path(os.environ["LINKBOT_RESULTS"]) / "backdrive.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    for row in out.values():
        assert abs(row["static"]["v1"]) < 1e-6 and row["breakaway"]["v1"] > 1e-5, row
        for case in ("slow", "fast", "reverse"):
            np.testing.assert_allclose(
                row[case]["resistance_Nm"],
                row[case]["expected_sliding_Nm"],
                rtol=0.04,
                atol=0.00003,
            )


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
