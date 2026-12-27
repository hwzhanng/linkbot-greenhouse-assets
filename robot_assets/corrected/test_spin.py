"""Single-point torsional resistance with and without the production pad's patch radius."""

import os, sys, json, traceback
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import torch
    from pxr import Gf, UsdGeom as G, UsdPhysics as P, PhysxSchema as X, UsdShade
    from harvest_context import HarvestContext, harvest_config

    sim = HarvestContext(harvest_config())
    s = sim.stage
    from read_materials import read_bench_materials

    read = read_bench_materials()
    for i, case in enumerate(("point", "pad")):
        for kind in ("Sphere", "Table"):
            path = f"/World/{case}/{kind}"
            src = read["fruit" if kind == "Sphere" else "index_pad"][0]
            if kind == "Sphere":
                shape = G.Sphere.Define(s, path)
                shape.CreateRadiusAttr(0.035)
                shape.AddTranslateOp().Set(Gf.Vec3d(i, 0, 0.035))
                p = shape.GetPrim()
                P.RigidBodyAPI.Apply(p)
                P.MassAPI.Apply(p).CreateMassAttr(0.2)
                X.PhysxRigidBodyAPI.Apply(p).CreateAngularDampingAttr(0.0)
            else:
                shape = G.Cube.Define(s, path)
                shape.CreateSizeAttr(1)
                shape.AddTranslateOp().Set(Gf.Vec3d(i, 0, -0.025))
                shape.AddScaleOp().Set(Gf.Vec3f(0.5, 0.5, 0.05))
                p = shape.GetPrim()
            P.CollisionAPI.Apply(p)
            col = X.PhysxCollisionAPI.Apply(p)
            col.CreateContactOffsetAttr(src["physxCollision:contactOffset"])
            col.CreateRestOffsetAttr(0.0)
            if case == "pad" and kind == "Table":
                col.CreateTorsionalPatchRadiusAttr(
                    src["physxCollision:torsionalPatchRadius"]
                )
                col.CreateMinTorsionalPatchRadiusAttr(
                    src["physxCollision:minTorsionalPatchRadius"]
                )
            mat = UsdShade.Material.Define(s, path + "Mat")
            api = P.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(src["physics:staticFriction"])
            api.CreateDynamicFrictionAttr(src["physics:dynamicFriction"])
            api.CreateRestitutionAttr(0.0)
            X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(
                src["physxMaterial:frictionCombineMode"]
            )
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, materialPurpose="physics")
    sim.reset()
    v = sim.physics_sim_view.create_rigid_body_view("/World/*/Sphere")
    for _ in range(40):
        sim.step(render=False)
    vel = torch.zeros((2, 6))
    vel[:, 5] = 10.0
    v.set_velocities(vel, torch.tensor([0, 1], dtype=torch.int32))
    for _ in range(160):
        sim.step(render=False)
    out = {
        p.split("/")[2]: float(q)
        for p, q in zip(v.prim_paths, v.get_velocities()[:, 5])
    }
    (Path(os.environ["LINKBOT_RESULTS"]) / "spin.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    assert abs(out["point"] - 10) < 0.1 and 0 <= out["pad"] < out["point"] - 0.1, out


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
