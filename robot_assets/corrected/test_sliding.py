"""Check signed linear and angular impulses on independent material-pair sliding benches."""

import json, os, sys, traceback
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from omni.physx import get_physx_simulation_interface
    from pxr import (
        Gf,
        PhysxSchema as X,
        UsdGeom as G,
        UsdPhysics as P,
        UsdShade,
        PhysicsSchemaTools as T,
        Sdf,
    )
    from harvest_context import HarvestContext, harvest_config
    from canopy_fracture import TrussFlexure
    from fruit_contact import CONFIG

    sim = HarvestContext(harvest_config())
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    from read_materials import read_bench_materials

    read = read_bench_materials()
    cases = [
        ("dry", "fruit", "index_pad", 0),
        ("wet", "fruit", "index_pad", 1),
        ("housing", "fruit", "index_housing", 0),
        ("leaf", "leaf", "index_pad", 0),
        ("pedicel", "pedicel", "index_pad", 0),
    ]
    ids = {}
    for i, (case, substrate, tip, wetness) in enumerate(cases):
        for label, shape, size, z in (
            (substrate, "Block", (0.06, 0.06, 0.02), 0.01),
            (tip, "Table", (1.0, 1.0, 0.04), -0.02),
        ):
            path = "/World/" + case + "/" + shape
            box = G.Cube.Define(stage, path)
            box.CreateSizeAttr(1.0)
            box.AddTranslateOp().Set(Gf.Vec3d(0, 2 * i, z))
            box.AddScaleOp().Set(Gf.Vec3f(*size))
            p = box.GetPrim()
            P.CollisionAPI.Apply(p)
            data = read[label][0]
            x = X.PhysxCollisionAPI.Apply(p)
            x.CreateContactOffsetAttr(data["physxCollision:contactOffset"])
            x.CreateRestOffsetAttr(0.0)
            mat = UsdShade.Material.Define(stage, path + "Mat")
            m = P.MaterialAPI.Apply(mat.GetPrim())
            scale = (
                1 - CONFIG["wet_friction_reduction"] * wetness
                if shape == "Block"
                else 1.0
            )
            m.CreateStaticFrictionAttr(data["physics:staticFriction"] * scale)
            m.CreateDynamicFrictionAttr(data["physics:dynamicFriction"] * scale)
            m.CreateRestitutionAttr(0.0)
            X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(
                data["physxMaterial:frictionCombineMode"] or "average"
            )
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, materialPurpose="physics")
            if shape == "Block":
                P.RigidBodyAPI.Apply(p)
                P.MassAPI.Apply(p).CreateMassAttr(0.2)
                X.PhysxRigidBodyAPI.Apply(p).CreateLinearDampingAttr(0.0)
                X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
                ids[T.sdfPathToInt(Sdf.Path(path))] = i

    # Route real contacts into the production truss integrator, with a known pivot and lever arm.
    from types import SimpleNamespace

    count = len(cases)
    probe = SimpleNamespace(
        actors=ids,
        base=np.array([[0.0, 2 * i - 0.1, 0.0] for i in range(count)]),
        impulse=np.zeros(count),
        tilt_impulse=np.zeros((count, 2)),
        surface_actors={},
        surface_moment_impulse={},
        surface_friction_moment={},
    )
    net = np.zeros((count, 2))

    def contacts(headers, data, anchors):
        TrussFlexure.contact(probe, headers, data, anchors)
        for h in headers:
            i, sign = (ids[h.actor0], 1) if h.actor0 in ids else (ids[h.actor1], -1)
            for p in data[
                h.contact_data_offset : h.contact_data_offset + h.num_contact_data
            ]:
                net[i, 0] += abs(np.dot(p.impulse, p.normal))
            for a in anchors[
                h.friction_anchors_offset : h.friction_anchors_offset
                + h.num_friction_anchors_data
            ]:
                net[i, 1] += sign * a.impulse[0]

    sub = get_physx_simulation_interface().subscribe_full_contact_report_events(
        contacts
    )
    sim.reset()
    view = sim.physics_sim_view.create_rigid_body_view("/World/*/Block")
    for _ in range(30):
        sim.step(render=False)
    net.fill(0)
    probe.impulse.fill(0)
    vel = torch.zeros((count, 6))
    vel[:, 0] = 0.85
    view.set_velocities(vel, torch.arange(count, dtype=torch.int32))
    for _ in range(48):
        sim.step(render=False)
    vs = dict(zip(view.prim_paths, view.get_velocities()[:, 0].tolist()))
    out = {}
    for i, (case, substrate, tip, wetness) in enumerate(cases):
        px = 0.2 * (vs["/World/" + case + "/Block"] - 0.85)
        out[case] = dict(
            momentum_Ns=px,
            reported_Ns=net[i, 1],
            mu=abs(px) / net[i, 0],
            Mz_Nms=probe.impulse[i],
            predicted_Mz_Nms=-0.1 * px,
        )
    (Path(os.environ["LINKBOT_RESULTS"]) / "sliding.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    for row in out.values():
        assert abs(row["momentum_Ns"] - row["reported_Ns"]) < 1e-4, row
        assert abs(row["Mz_Nms"] - row["predicted_Mz_Nms"]) < 0.00015, row
    assert abs(out["wet"]["mu"] / out["dry"]["mu"] - 0.7) < 0.005
    assert sub


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
