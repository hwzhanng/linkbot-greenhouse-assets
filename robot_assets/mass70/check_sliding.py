"""Compare both PhysX contact streams with horizontal momentum on a sliding 200 g block."""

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
    from isaaclab.sim import SimulationCfg, SimulationContext
    from omni.physx import get_physx_simulation_interface
    from pxr import Gf, PhysxSchema as X, UsdGeom, UsdPhysics as P, UsdShade

    hz = 960
    cfg = SimulationCfg(device="cpu", dt=1 / hz)
    cfg.physx.friction_offset_threshold = cfg.physx.friction_correlation_distance = (
        0.001
    )
    cfg.physx.enable_external_forces_every_iteration = True
    sim = SimulationContext(cfg)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    read = json.loads((HERE / "hidden_native.json").read_text())["shape_materials"]
    for label, shape_name, size, z in (
        ("fruit", "Block", (0.06, 0.06, 0.02), 0.01),
        ("index_pad", "Table", (1.0, 1.0, 0.04), -0.02),
    ):
        box = UsdGeom.Cube.Define(stage, "/World/" + shape_name)
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z))
        box.AddScaleOp().Set(Gf.Vec3f(*size))
        prim = box.GetPrim()
        P.CollisionAPI.Apply(prim)
        c = X.PhysxCollisionAPI.Apply(prim)
        data = read[label][0]
        c.CreateContactOffsetAttr(data["physxCollision:contactOffset"])
        c.CreateRestOffsetAttr(0.0)
        mat = UsdShade.Material.Define(stage, "/World/" + shape_name + "Material")
        values = P.MaterialAPI.Apply(mat.GetPrim())
        values.CreateStaticFrictionAttr(data["physics:staticFriction"])
        values.CreateDynamicFrictionAttr(data["physics:dynamicFriction"])
        values.CreateRestitutionAttr(0.0)
        X.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(
            data["physxMaterial:frictionCombineMode"]
        )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
        if shape_name == "Block":
            P.RigidBodyAPI.Apply(prim)
            P.MassAPI.Apply(prim).CreateMassAttr(0.2)
            X.PhysxRigidBodyAPI.Apply(prim).CreateLinearDampingAttr(0.0)
            X.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
    sums = np.zeros(5)

    def contacts(headers, points, anchors):
        for h in headers:
            for p in points[
                h.contact_data_offset : h.contact_data_offset + h.num_contact_data
            ]:
                sums[0] += np.linalg.norm(np.cross(p.impulse, p.normal))
                sums[1] += abs(np.dot(p.impulse, p.normal))
            for a in anchors[
                h.friction_anchors_offset : h.friction_anchors_offset
                + h.num_friction_anchors_data
            ]:
                sums[2] += a.impulse[0]
                sums[3] += 1

    sub = get_physx_simulation_interface().subscribe_full_contact_report_events(
        contacts
    )
    sim.reset()
    view = sim.physics_sim_view.create_rigid_body_view("/World/Block")
    for _ in range(30):
        sim.step(render=False)
    sums.fill(0)
    velocity = torch.tensor([[0.85, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    view.set_velocities(velocity, torch.tensor([0], dtype=torch.int32))
    vx0 = float(view.get_velocities()[0, 0])
    for _ in range(48):
        sim.step(render=False)
    vx1 = float(view.get_velocities()[0, 0])
    dx = 0.2 * (vx1 - vx0)
    out = dict(
        steps=48,
        hz=hz,
        mass_kg=0.2,
        initial_vx_m_s=vx0,
        final_vx_m_s=vx1,
        contact_cross_normal_Ns=sums[0],
        normal_Ns=sums[1],
        anchor_x_abs_net_Ns=abs(sums[2]),
        anchor_samples=int(sums[3]),
        body_delta_px_Ns=dx,
        mu_from_momentum=abs(dx) / sums[1],
        mu_from_anchors=abs(sums[2]) / sums[1],
    )
    (HERE / "hidden_sliding.json").write_text(json.dumps(out, indent=2) + "\n")
    assert sub and vx1 > 0 and abs(dx) > 0.01 and sums[0] < 1e-5
    assert sums[3] > 0 and abs(abs(dx) - abs(sums[2])) < 0.002, out


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
