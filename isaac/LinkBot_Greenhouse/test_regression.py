"""Probe effective PhysX settings and same-scene episode state on one whole plant."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from harvest_context import HarvestContext, harvest_config
    from pxr import UsdPhysics as P

    from greenhouse_robot import load_greenhouse
    from robot import Robot, spawn

    target = "F_R02_P03_T02_02"
    name = "AZ_" + target[2:]
    cfg = harvest_config()
    keys = (
        "friction_offset_threshold",
        "friction_correlation_distance",
        "enable_external_forces_every_iteration",
        "enable_ccd",
        "bounce_threshold_velocity",
    )
    default_cfg = {k: getattr(cfg.physx, k) for k in keys}
    cfg.physx.friction_offset_threshold = cfg.physx.friction_correlation_distance = (
        0.001
    )
    cfg.physx.enable_external_forces_every_iteration = True
    plain = os.getenv("HARVEST_PLAIN_CONTEXT") == "1"
    if plain:
        from isaaclab.sim import SimulationContext, SimulationCfg

        cfg = SimulationCfg(device="cpu", dt=1 / 960)
    sim = SimulationContext(cfg) if plain else HarvestContext(cfg)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    load_greenhouse(sim.stage, "R02-P03")
    from hand_greenhouse import CanopyInteraction

    motion = json.loads((HERE / "robot/fixture_mount.json").read_text())
    spawn(sim.stage, position=motion["base"], yaw_degrees=motion["mount_yaw_deg"])
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    crop = CanopyInteraction(sim)
    stage = sim.stage
    out = {
        "target": target,
        "nfruit": len(crop.fracture.keys),
        "configured": default_cfg,
    }
    scene = next(p for p in stage.Traverse() if p.IsA(P.Scene))

    from read_materials import attrs, shape_report

    out["scene"] = attrs(
        scene,
        [
            "physxScene:" + n
            for n in (
                "solverType",
                "timeStepsPerSecond",
                "frictionType",
                "frictionOffsetThreshold",
                "frictionCorrelationDistance",
                "enableExternalForcesEveryIteration",
                "enableCCD",
                "bounceThreshold",
                "minVelocityIterationCount",
                "maxVelocityIterationCount",
            )
        ],
    )
    root = "/World/Crop/Context/"
    from substrate import check_substrates

    out["substrate_materials"] = check_substrates(stage, root.rstrip("/"))
    organ = next(p for p in stage.GetPrimAtPath(root + "SimBranch").GetChildren())
    prims = {
        "branch": organ,
        "fruit_core": stage.GetPrimAtPath(root + "SimFruit/" + target),
        "fruit_sector": stage.GetPrimAtPath(
            "/World/Crop/SoftFruit/" + target + "/Patch00"
        ),
        "robot": stage.GetPrimAtPath("/World/Robot"),
    }
    out["iterations"] = {
        k: attrs(
            p,
            [
                "physxArticulation:" + s if k == "robot" else "physxRigidBody:" + s
                for s in (
                    "solverPositionIterationCount",
                    "solverVelocityIterationCount",
                )
            ],
        )
        for k, p in prims.items()
    }
    out["shape_materials"] = shape_report(stage, target=target)
    fr = robot.view.get_dof_friction_properties()[0].cpu().numpy()
    out["joint_friction"] = {
        "order": ["static_effort", "dynamic_effort", "viscous_coefficient"],
        "nonzero_counts": np.count_nonzero(fr, axis=0).tolist(),
        "native_values": dict(zip(robot.names, fr.tolist())),
    }
    legacy = robot.view.get_dof_friction_coefficients()[0].cpu().numpy()
    out["joint_friction"]["legacy_dimensionless"] = dict(
        zip(robot.names, legacy.tolist())
    )
    spec = json.loads((HERE / "robot/parameters.json").read_text())["joints"]
    for idx, n in enumerate(robot.names):
        expected = (
            [
                spec[n][k]
                for k in (
                    "static_friction_Nm",
                    "dynamic_friction_Nm",
                    "viscous_friction_Nm_s_rad",
                )
            ]
            if n in spec
            else [0, 0, 0]
        )
        np.testing.assert_allclose(fr[idx], expected, rtol=1e-5, atol=1e-8, err_msg=n)
    assert np.all(legacy == 0)
    assert out["shape_materials"]["leaf"][0]["material"].endswith("/Leaf")
    assert out["shape_materials"]["pedicel"][0]["material"].endswith("/Pedicel")

    def initial_state():
        views = list(crop.recontact.banks) + [crop.history.patches]
        return {
            path: (pos.clone(), vel.clone())
            for view in views
            for path, pos, vel in zip(
                view.prim_paths, view.get_transforms(), view.get_velocities()
            )
        }

    poses = initial_state()
    joint = P.Joint.Get(stage, root + "Joints/" + name)
    assert joint.GetJointEnabledAttr().Get()
    baseline_inertia = crop.flexure.inertia.copy()

    def detach():
        fc = crop.fracture
        idx = fc.index[name]
        old = fc.threshold[idx].clone()
        fc.threshold[idx] = -1
        crop.step()
        fc.threshold[idx] = old
        assert (
            not joint.GetJointEnabledAttr().Get()
            and not fc.active[idx]
            and target not in crop.flexure.fruit_truss
        )

    def move_leaf():
        rc = crop.recontact
        by_actor = {
            path: (bank, i)
            for bank in rc.banks
            for i, path in enumerate(bank.prim_paths)
        }
        leafidx = next(
            int(i) for pair in rc.pairs for i in pair if rc.names[i].startswith("L_")
        )
        view, index = by_actor[rc.paths[leafidx][0]]
        positions = view.get_transforms().clone()
        moved = positions.clone()
        moved[index, 2] += 1.0
        select = torch.tensor([index], device=moved.device, dtype=torch.int32)
        view.set_transforms(moved, select)
        rc.update()
        view.set_transforms(positions, select)
        removed = list(rc.removed)
        assert removed, "expected at least one cleared filter"

        return removed

    trials = []
    for i in range(2):
        detach()
        crop.history.response(0.16 * crop.history.radius, 0.10)
        assert crop.history.set_m.any() and crop.history.delay.any()
        assert crop.station_history is None
        removed = move_leaf()
        assert all(t not in r.GetTargets() for r, t in removed)
        if i == 0:
            sim.reset()
        else:
            crop.reset()
        robot.reset()
        now = initial_state()
        assert poses.keys() == now.keys()
        err = max(
            float((p - now[path][0]).abs().max()) for path, (p, v) in poses.items()
        )
        dv = max(
            float((v - now[path][1]).abs().max()) for path, (p, v) in poses.items()
        )
        assert err < 2e-5 and dv < 2e-5, (err, dv)
        assert (
            crop.fracture.active.all()
            and target in crop.flexure.fruit_truss
            and joint.GetJointEnabledAttr().Get()
        )
        np.testing.assert_allclose(crop.flexure.inertia, baseline_inertia, atol=1e-11)
        assert (
            all(t in r.GetTargets() for r, t in removed)
            and not crop.recontact.armed.any()
        )
        assert not crop.history.set_m.any() and not crop.history.delay.any()
        trials.append(
            dict(
                actors=len(now),
                plant_fruits=len(crop.fracture.keys),
                filter_relations=len(removed),
                max_pose_error=err,
                max_velocity_error=dv,
            )
        )
    out["episodes"] = trials
    crop.close()
    (
        Path(os.environ["LINKBOT_RESULTS"])
        / ("regression_wet_plain.json" if plain else "regression.json")
    ).write_text(json.dumps(out, indent=2) + "\n")


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
