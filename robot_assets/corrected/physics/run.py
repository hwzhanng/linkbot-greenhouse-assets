"""Launch a local metric greenhouse asset and optionally exercise its rigid-body physics."""
import argparse
import json
from pathlib import Path
from importlib.metadata import version

from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--scene", choices=["fruit_library", "sorting", "plant", "greenhouse_pick", "greenhouse_rigid"], default="sorting")
parser.add_argument("--hz", type=int, default=240)
parser.add_argument("--test", action="store_true", help="Apply a controlled drop or pull and save runtime measurements.")
parser.add_argument("--save-poses", action="store_true", help="Save final runtime transforms for the RTX viewer.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
if args.hz < 60:
    parser.error("Use a simulation frequency of at least 60 Hz.")
app = AppLauncher(args).app

import numpy as np
import torch
from isaaclab.sim import SimulationCfg, SimulationContext
from omni.physx import get_physx_interface
from omni.physx.bindings._physx import SimulationEvent
from scipy.spatial.transform import Rotation
from pxr import Gf, PhysicsSchemaTools, Tf, Usd, UsdGeom, UsdLux, UsdPhysics


def run():
    cfg = SimulationCfg(dt=1/args.hz, device=args.device, gravity=(0, 0, -9.81))
    cfg.physx.solver_type = 1
    cfg.physx.bounce_threshold_velocity = .15
    cfg.physx.friction_correlation_distance = .001
    sim = SimulationContext(cfg)
    stage = sim.stage
    whole = args.scene == "greenhouse_rigid"
    UsdGeom.Xform.Define(stage, "/World/Asset").GetPrim().GetReferences().AddReference(
        str(HERE/"scenes"/(args.scene+(".usda" if whole else ".usdc"))))
    if not whole:
        floor = UsdGeom.Cube.Define(stage, "/World/Floor")
        floor.CreateSizeAttr(1)
        floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.05))
        floor.AddScaleOp().Set(Gf.Vec3f(24, 32, .1))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(650)
    groups = {"sorting": "/World/Asset/Station", "greenhouse_pick": "/World/Asset/Picking"} if whole else {args.scene: "/World/Asset"}
    targets = {"sorting": "TS-F021", "plant": "LA-017/T01.03",
               "greenhouse_pick": "R03-P04/T01.03", "fruit_library": "LA-F06"}
    experiments = []
    scene_info = {}
    for key, root in groups.items():
        scene_info[key] = json.loads((HERE/"build"/(key+".json")).read_text())
        data = scene_info[key]["bodies"]
        paths = [f"{root}/Fruit/{Tf.MakeValidIdentifier(name)}" for name in data]
        name = targets[key]
        target = paths[list(data).index(name)]
        if args.test and key in {"sorting", "fruit_library"}:
            lift_paths = paths if key == "fruit_library" else [target]
            for path in lift_paths:
                translate = stage.GetPrimAtPath(path).GetAttribute("xformOp:translate")
                translate.Set(translate.Get() + Gf.Vec3d(0, 0, .10))
        experiments.append((key, paths, target))
    camera = stage.GetPrimAtPath(experiments[-1][2])
    focus = np.array(UsdGeom.Xformable(camera).ComputeLocalToWorldTransform(0).ExtractTranslation())
    sim.set_camera_view(eye=(focus+[.75, -1.65, .8]).tolist(), target=focus.tolist())
    breaks = []
    step = -1

    def on_break(event):
        if event.type == int(SimulationEvent.JOINT_BREAK):
            path = str(PhysicsSchemaTools.decodeSdfPath(*event.payload["jointPath"]))
            breaks.append({"path": path, "step": step})

    events = get_physx_interface().get_simulation_event_stream_v2()
    subscription = events.create_subscription_to_pop(on_break)
    sim.reset()
    records = []
    for key, paths, target in experiments:
        view = sim.physics_sim_view.create_rigid_body_view(target.rsplit("/", 1)[0]+"/*")
        assert set(view.prim_paths) == set(paths), (key, view.count)
        idx = view.prim_paths.index(target)
        records.append({"key": key, "view": view, "idx": idx,
                        "initial": view.get_transforms().cpu().numpy().copy()[:, :3], "history": [],
                        "velocity": []})
    for rec in records:
        if rec["key"] not in {"plant", "greenhouse_pick"}:
            continue
        idx = rec["idx"]
        neighbors = np.delete(rec["initial"]-rec["initial"][idx], idx, axis=0)
        # Find a horizontal withdrawal direction with clearance from surrounding berries.
        angles = np.arange(180)*np.pi/90
        candidates = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)])
        distances = np.linalg.norm(neighbors[:, None, :] - .06*candidates[None, :, :], axis=2)
        direction = candidates[np.argmax(distances.min(axis=0))]
        rec["direction"] = torch.tensor(direction, dtype=torch.float32, device=args.device)
        rec["start"] = torch.tensor(rec["initial"][idx], device=args.device)
        rec["mass"] = rec["view"].get_masses()[idx, 0].clone()
        rec["joint"] = rec["view"].prim_paths[idx].replace("/Fruit/", "/Joints/")
    steps = 3*args.hz
    for step in range(steps):
        for rec in records:
            if not args.test or "joint" not in rec or step < args.hz//2:
                continue
            view, idx = rec["view"], rec["idx"]
            direction = rec["direction"]
            released = next((e["step"] for e in breaks if e["path"] == rec["joint"]), None)
            if released is None:
                force = direction*(2.0 if step < args.hz else 24.0)
            else:
                # A virtual gripper supports the detached sample and withdraws 80 mm.
                elapsed = (step - released)/args.hz
                displacement = min(.08, .12*elapsed)
                velocity = .12*direction if displacement < .08 else 0.0*direction
                error = rec["start"] + direction*displacement - view.get_transforms()[idx, :3]
                force = rec["mass"]*(400*error + 40*(velocity-view.get_velocities()[idx, :3]))
                force[2] += rec["mass"]*9.81
            forces = torch.zeros((view.count, 3), device=args.device)
            forces[idx] = force
            view.apply_forces(forces, torch.tensor([idx], dtype=torch.int32, device=args.device), True)
        sim.step(render=not args.headless and step % max(1, args.hz//60) == 0)
        events.pump()
        for rec in records:
            pose = rec["view"].get_transforms().cpu().numpy()
            vel = rec["view"].get_velocities().cpu().numpy()
            if not np.isfinite(pose).all() or not np.isfinite(vel).all():
                raise ValueError("Nonfinite runtime state for "+rec["key"])
            rec["history"].append(pose[:, :3].copy())
            rec["velocity"].append(vel[:, :3].copy())
    report = {"scene": args.scene, "hz": args.hz, "steps": steps, "device": args.device,
              "isaaclab": version("isaaclab"), "isaacsim": version("isaacsim"), "tests": {}}
    if args.test:
        for rec in records:
            idx, key = rec["idx"], rec["key"]
            trajectory = np.stack(rec["history"])
            velocity = np.stack(rec["velocity"])
            delta = trajectory - rec["initial"]
            drift = np.linalg.norm(delta, axis=2)
            result = {"bodies": rec["view"].count, "target": targets[key]}
            expected_mass = json.loads((HERE/"scenes/mass_properties.json").read_text())[key]
            expected = {Tf.MakeValidIdentifier(name): info["mass_kg"] for name, info in expected_mass.items()}
            actual = rec["view"].get_masses().cpu().numpy().ravel()
            expected = [expected[path.split("/")[-1]] for path in rec["view"].prim_paths]
            result["max_loaded_mass_error_kg"] = float(np.max(np.abs(actual - expected)))
            if key in {"plant", "greenhouse_pick"}:
                result.update(max_hold_displacement_m=float(drift[:args.hz].max()),
                              pulled_target_max_travel_m=float(drift[args.hz:, idx].max()),
                              other_fruit_max_travel_m=float(np.delete(drift, idx, axis=1).max()))
                expected_joint = rec["view"].prim_paths[idx].replace("/Fruit/", "/Joints/")
                group = expected_joint.rsplit("/", 1)[0]+"/"
                result["break_events"] = [e for e in breaks if e["path"].startswith(group)]
                expected_break = len(result["break_events"]) == 1 and result["break_events"][0]["path"] == expected_joint
                result["pass"] = (expected_break and args.hz <= result["break_events"][0]["step"] < args.hz+args.hz//8 and
                                  result["max_hold_displacement_m"] < .002 and
                                  result["pulled_target_max_travel_m"] > .05 and
                                  result["other_fruit_max_travel_m"] < .002)
            else:
                n = args.hz//12
                g = -(velocity[n-1, idx, 2]-velocity[0, idx, 2])*args.hz/(n-1)
                end_speed = np.linalg.norm(velocity[-1], axis=1)
                result.update(freefall_acceleration_m_s2=float(g), target_final_drop_m=float(-delta[-1, idx, 2]),
                              max_final_speed_m_s=float(end_speed.max()),
                              bodies_within_15mm_of_support_height=int(np.sum(np.abs(delta[-1,:,2]
                                  + (.1 if key == "fruit_library" else np.eye(1, len(end_speed), idx)[0]*.1)) < .015)))
                # Measure the mesh-to-plane gap at the final simulated orientation.
                target_path = rec["view"].prim_paths[idx]
                body_name = next(p["name"] for p in scene_info[key]["parts"]
                                 if p["body"] == targets[key] and p["pericarp"])
                skin = next(p for p in stage.GetPrimAtPath(target_path).GetChildren()
                            if p.GetDisplayName() == body_name)
                points = np.asarray(UsdGeom.Mesh(skin).GetPointsAttr().Get())
                pose = rec["view"].get_transforms()[idx].cpu().numpy()
                min_z = float((Rotation.from_quat(pose[3:]).apply(points)[:, 2] + pose[2]).min())
                pad_z = 0.0
                if key == "sorting":
                    fixture = stage.GetPrimAtPath(target_path.split("/Fruit/")[0]+"/Fixture")
                    mat = next(p for p in fixture.GetChildren() if p.GetDisplayName().startswith("I01 removable inspection mat"))
                    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(mat)
                    pad_z = float(bbox.ComputeAlignedRange().GetMax()[2])
                result["target_skin_to_support_m"] = min_z-pad_z
                result["pass"] = (abs(result["target_skin_to_support_m"]) < .002 and abs(g-9.81) < .15 and .085 < result["target_final_drop_m"] < .115 and
                                  result["bodies_within_15mm_of_support_height"] == len(end_speed) and
                                  result["max_final_speed_m_s"] < .03)
            result["pass"] = result["pass"] and result["max_loaded_mass_error_kg"] < 1e-6
            report["tests"][key] = result
        out = HERE/"results"
        out.mkdir(exist_ok=True)
        (out/f"{args.scene}_{args.hz}hz_{args.device.replace(':','')}.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
        if not all(case["pass"] for case in report["tests"].values()):
            raise RuntimeError("Physics validation failed. See the runtime measurements.")
    if args.save_poses:
        state = {"scene": args.scene, "hz": args.hz, "test": args.test, "broken_joints": [e["path"] for e in breaks],
                 "world_poses_xyzw": {}}
        for rec in records:
            view = rec["view"]
            state["world_poses_xyzw"].update(zip(view.prim_paths, view.get_transforms().cpu().tolist()))
        out = HERE/"results"
        out.mkdir(exist_ok=True)
        (out/f"{args.scene}_poses.json").write_text(json.dumps(state))
    if not args.test and not args.headless:
        while app.is_running():
            sim.step(render=True)


try:
    run()
except Exception:
    import os
    import sys
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=args.headless)
