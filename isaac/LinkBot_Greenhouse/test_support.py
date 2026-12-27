"""Static load transfer on the optional free-standing 70 kg robot with all wheels braked."""

from pathlib import Path
import json, os, sys, traceback
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from pxr import (
        Gf,
        UsdGeom as G,
        UsdPhysics as P,
        PhysxSchema as X,
        UsdShade,
        PhysicsSchemaTools as T,
    )
    from omni.physx import get_physx_simulation_interface
    from harvest_context import HarvestContext, harvest_config
    from robot import Robot, spawn

    sim = HarvestContext(harvest_config())
    s = sim.stage
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    os.environ["LINKBOT_ASSET"] = str(HERE / "robot/free_robot.usda")
    spawn(s, position=(0.0, 0.0, 1.253))
    X.PhysxContactReportAPI.Apply(
        s.GetPrimAtPath("/World/Robot/base_link")
    ).CreateThresholdAttr(0.0)
    floor = G.Cube.Define(s, "/World/Ground")
    floor.CreateSizeAttr(1)
    floor.AddScaleOp().Set(Gf.Vec3f(4, 4, 0.1))
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.5))
    P.CollisionAPI.Apply(floor.GetPrim())
    mat = UsdShade.Material.Define(s, "/World/GroundMat")
    m = P.MaterialAPI.Apply(mat.GetPrim())
    m.CreateStaticFrictionAttr(0.65)
    m.CreateDynamicFrictionAttr(0.50)
    m.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(
        mat, materialPurpose="physics"
    )
    count = {}
    moment = 0

    def cb(hs, data):
        nonlocal moment
        for h in hs:
            a, b = str(T.intToSdfPath(h.collider0)), str(T.intToSdfPath(h.collider1))
            if "/World/Ground" not in (a, b):
                continue
            path = b if a == "/World/Ground" else a
            for hit in data[
                h.contact_data_offset : h.contact_data_offset + h.num_contact_data
            ]:
                v = abs(hit.impulse[2]) * 960
                count[path] = count.get(path, 0) + v
                moment += hit.position[0] * v

    sub = get_physx_simulation_interface().subscribe_contact_report_events(cb)
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    v = robot.view
    assert not v.shared_metatype.fixed_base
    mass = float(v.get_masses().sum())
    base = list(v.shared_metatype.link_names).index("base_link")
    f = torch.zeros((1, len(v.shared_metatype.link_names), 3))
    at = f.clone()
    at[0, base] = torch.tensor([0, 0, 1.00])
    rec = []
    for step in range(1250):
        count.clear()
        moment = 0.0
        robot.command(robot.home)
        load = 60.0 if 550 <= step < 1050 else 0.0
        if load:
            f[0, base, 0] = load
            v.apply_forces_and_torques_at_position(f, None, at, robot.index, True)
        sim.step(render=False)
        rec.append(
            (
                step,
                load,
                sum(count.values()),
                moment,
                len([val for val in count.values() if val > 1.0]),
                *v.get_root_transforms()[0, :3].tolist(),
            )
        )
    arr = np.asarray(rec)

    def stat(a, b):
        win = arr[a:b]
        return dict(
            mean_normal_N=float(win[:, 2].mean()),
            cop_x_m=float(win[:, 3].sum() / win[:, 2].sum()),
            min_loaded_contacts=int(win[:, 4].min()),
            root_x_m=float(win[:, 5].mean()),
        )

    quiet, push = stat(380, 540), stat(880, 1030)
    out = dict(
        fixed_base=False,
        mass_kg=mass,
        quiet=quiet,
        push_60N_at_1m=push,
        observed_cop_shift_m=push["cop_x_m"] - quiet["cop_x_m"],
        expected_rigid_shift_m=60 / (mass * 9.81),
    )
    (Path(os.environ["LINKBOT_RESULTS"]) / "support.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    assert sub and abs(quiet["mean_normal_N"] - mass * 9.81) < 0.03 * mass * 9.81
    assert abs(out["observed_cop_shift_m"] - out["expected_rigid_shift_m"]) < 0.014, out


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
