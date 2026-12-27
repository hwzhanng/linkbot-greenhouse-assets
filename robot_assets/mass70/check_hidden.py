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
    from isaaclab.sim import SimulationCfg, SimulationContext
    from pxr import Usd, UsdPhysics as P, UsdShade

    from greenhouse_robot import load_greenhouse
    from robot import Robot, spawn

    target = "F_R02_P03_T02_02"
    name = "AZ_" + target[2:]
    cfg = SimulationCfg(dt=1 / 960, device="cpu", enable_scene_query_support=True)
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
    sim = SimulationContext(cfg)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    load_greenhouse(sim.stage, "R02-P03")
    from hand_greenhouse import CanopyInteraction

    motion = json.loads((HERE / "greenhouse/motion.json").read_text())
    spawn(sim.stage, position=motion["base"], yaw_degrees=motion["mount_yaw_deg"])
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    crop = CanopyInteraction(sim)
    stage = sim.stage
    out = {
        "target": target,
        "nfruit": len(crop.fracture.keys),
        "ordinary_isaaclab_config": default_cfg,
    }
    scene = next(p for p in stage.Traverse() if p.IsA(P.Scene))

    def attrs(prim, names):
        return {
            n: prim.GetAttribute(n).Get() if prim.GetAttribute(n) else None
            for n in names
        }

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
    out["shape_materials"] = {}
    for label, p in [
        ("fruit", prims["fruit_sector"]),
        ("index_housing", stage.GetPrimAtPath("/World/Robot/right_hand_index_link3")),
        ("index_pad", stage.GetPrimAtPath("/World/Robot/right_hand_index_link3_pad")),
        ("leaf", next(iter(stage.GetPrimAtPath(root + "SimLeaf").GetChildren()))),
        ("pedicel", stage.GetPrimAtPath(root + "SimPedicel/P_" + target[2:])),
    ]:
        rows = {}
        for shape in Usd.PrimRange(p):
            if not shape.HasAPI(P.CollisionAPI):
                continue
            material, _ = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial(
                "physics"
            )
            props = [
                "physics:staticFriction",
                "physics:dynamicFriction",
                "physics:restitution",
                "physxMaterial:frictionCombineMode",
            ]
            row = {
                "material": str(material.GetPath()) if material else None,
                **(
                    attrs(material.GetPrim(), props)
                    if material
                    else dict.fromkeys(props)
                ),
                **attrs(
                    shape,
                    [
                        "physxCollision:contactOffset",
                        "physxCollision:restOffset",
                        "physxCollision:torsionalPatchRadius",
                        "physxCollision:minTorsionalPatchRadius",
                    ],
                ),
            }
            key = json.dumps(row, sort_keys=True)
            if key not in rows:
                rows[key] = dict(**row, shape=str(shape.GetPath()), shape_count=0)
            rows[key]["shape_count"] += 1
        out["shape_materials"][label] = list(rows.values())
        assert rows, label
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
    # Only the failure threshold of one fruit changes in memory. The ordinary failure path makes the edit.
    fc = crop.fracture
    joint = P.Joint.Get(stage, root + "Joints/" + name)
    idx = fc.index[name]

    def state():
        return {
            "usd_joint_enabled": joint.GetJointEnabledAttr().Get(),
            "fracture_active": bool(fc.active[idx]),
            "support_tracks_fruit": target in crop.flexure.fruit_truss,
        }

    out["reset_test"] = {"initial": state()}
    limit = fc.threshold[idx].clone()
    fc.threshold[idx] = -1.0
    crop.step()
    fc.threshold[idx] = limit
    out["reset_test"]["after_diagnostic_release"] = state()
    assert not fc.active[idx] and not joint.GetJointEnabledAttr().Get()

    rc = crop.recontact
    # Move one filtered leaf in memory and run the real clearance/rearming code.
    # No physics step is taken while the leaf is displaced.
    by_actor = {
        path: (bank, i) for bank in rc.banks for i, path in enumerate(bank.prim_paths)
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

    def filter_state():
        return {
            "sampled_relations": len(removed),
            "original_targets_present": sum(t in r.GetTargets() for r, t in removed),
            "armed_count": int(rc.armed.sum()),
            "restored_counter": int(rc.restored),
        }

    out["recontact_test"] = {
        "initial_pair_count": len(rc.pairs),
        "translated_leaf": rc.names[leafidx],
        "after_clearance": filter_state(),
    }
    robot.reset()
    out["reset_test"]["after_robot_reset"] = state()
    sim.reset()
    out["reset_test"]["after_sim_reset"] = state()
    out["recontact_test"]["after_sim_reset"] = filter_state()
    rc.reset()
    out["recontact_test"]["after_recontact_reset"] = filter_state()
    crop.close()
    fresh = CanopyInteraction(sim)
    out["reset_test"]["after_recreating_interaction"] = {
        "usd_joint_enabled": joint.GetJointEnabledAttr().Get(),
        "fracture_active": bool(fresh.fracture.active[fresh.fracture.index[name]]),
        "support_tracks_fruit": target in fresh.flexure.fruit_truss,
    }
    fresh.close()
    (HERE / "hidden_native.json").write_text(json.dumps(out, indent=2) + "\n")


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
