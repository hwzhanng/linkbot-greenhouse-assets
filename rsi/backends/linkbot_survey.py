"""Live RGB-D survey and arm parking at the released R02-P03 fixed workcell."""

from __future__ import annotations

import hashlib
import json
import math
import random
import os
from importlib.metadata import version

from backends.linkbot_harvest_tools import HarvestTools, estimated_ripeness
from backends.linkbot_harvest_tools import redness_from_hue as redness_from_hue
from backends.linkbot_motion_tools import MotionTools
from backends.linkbot_observation import RobotObservations, png
from module.robotics.factory import build_robotics_bundle
from module.sim.linkbot import (
    pick_reset,
    PICK_TASK,
    STATION_TASK,
    STATION_TASKS,
    WRIST_TASK,
)
from module.sim.linkbot_tools import LINKBOT_PRIMITIVES
from module.sim.ports import PUBLIC_PRIMITIVE_NAMES
from proto import ArmSide

PLANT = STATION_TASK.target_zones[0]
BAY = 2  # zero-based P03
SITE = (-2.15, -4.53, 0.946)
MATCH_M = 0.025


class SurveyCamera:
    def __init__(self, scene, offset, station=None):
        import omni.replicator.core as rep
        from pxr import UsdGeom, UsdLux

        self.scene = scene
        self.offset = offset
        self.station = station
        self.site = station["site"] if station else SITE
        stage = scene.workcell.sim.stage
        rig = "/World/HandContact/RsiSurvey"
        cam = UsdGeom.Camera.Define(stage, rig + "/Camera")
        cam.CreateHorizontalApertureAttr(36)
        cam.CreateVerticalApertureAttr(28.8)
        cam.CreateFocalLengthAttr(30)
        cam.CreateClippingRangeAttr((0.018, 30))
        self.xform = cam.AddTransformOp()
        dome = UsdLux.DomeLight.Define(stage, rig + "/Dome")
        dome.CreateIntensityAttr(1700)
        sun = UsdLux.DistantLight.Define(stage, rig + "/Sun")
        sun.CreateIntensityAttr(1000)
        sun.AddRotateXYZOp().Set((28, -34, -22))
        lamp = UsdLux.RectLight.Define(stage, rig + "/Lamp")
        lamp.CreateWidthAttr(0.62)
        lamp.CreateHeightAttr(0.55)
        lamp.CreateIntensityAttr(1400)
        self.lamp = lamp.AddTransformOp()
        self.rep = rep
        rep.orchestrator.set_capture_on_play(False)
        self.product = rep.create.render_product(str(cam.GetPath()), (640, 512))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        for a in (self.rgb, self.depth):
            a.attach([self.product])
        self.pose(0)

    def pose(self, shift):
        import numpy as np
        from pxr import Gf

        eye = np.array(SITE) + [-0.63, -0.11 + self.offset + shift, 0.025]
        if self.station:
            eye = np.asarray(self.station["eye"]) + [0, self.offset + shift, 0]
        mat = (
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*self.site), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
        self.xform.Set(mat)
        light = Gf.Matrix4d(mat)
        light.SetTranslateOnly(Gf.Vec3d(*(eye + [0, -0.10, 0.18])))
        self.lamp.Set(light)
        return mat

    def capture(self, shift):
        import numpy as np
        from crop_vision import detect

        mat = self.pose(shift)
        self.rep.orchestrator.step(rt_subframes=6, delta_time=0, pause_timeline=False)
        rgb = np.asarray(self.rgb.get_data())[:, :, :3].copy()
        depth = np.asarray(self.depth.get_data()).reshape(512, 640).copy()
        if rgb.std() < 5 or not np.any(np.isfinite(depth) & (depth > 0)):
            raise RuntimeError("Empty live RTX RGB-D frame")
        self.depth_frame = (depth, np.asarray(mat), 30 * 640 / 36)
        return rgb, detect(rgb, depth, np.asarray(mat), 30 * 640 / 36, self.site)

    def close(self):
        for annotator in (self.rgb, self.depth):
            annotator.detach([self.product])
        self.product.destroy()


def release_episode_stage(backend):
    """Discard the previous simulator world, including callbacks, physics views and camera."""
    import gc
    from harvest_context import HarvestContext
    from isaacsim.core.utils.stage import create_new_stage
    import omni.kit.app

    sim = backend.scene.workcell.sim if backend.scene is not None else None
    backend.close()
    # Isaac Lab's STOP handler renders until resume. Drop it before dispatching STOP.
    HarvestContext.clear_instance()
    if sim is not None:
        sim.stop()
    gc.collect()
    create_new_stage()
    omni.kit.app.get_app().update()


class LinkBotSurvey(MotionTools, HarvestTools, RobotObservations):
    def __init__(self, root, sensor, archive_sha=None, basket_collider="box", stations=None):
        super().__init__(lambda side: self.scene.ports_for(side)[0], self._track)
        self.root, self.sensor = root, sensor
        self.archive_sha = archive_sha
        self.basket_collider = basket_collider
        self.stations = stations or {}
        self.scene = self.camera = None
        self.task_spec = STATION_TASK
        self.goal_pose = None
        self.epoch = 0
        self.parked = False
        self.seen = {}
        self.confirmed = None
        self.confirmed_id = None
        self.frame = None

    def reset(self, task_spec, seed, *, station=None):
        import torch

        if task_spec not in STATION_TASKS:
            raise ValueError(f"Unsupported fixed-station task: {task_spec.task_id}")
        if self.scene is not None:
            raise RuntimeError("This worker requires a fresh process for each episode")
        self.task_spec = task_spec
        self.fixed_camera = True
        rng = random.Random(seed)
        from backends.pick_basket import station_for

        self.plant, reset_index = pick_reset(seed) if task_spec == PICK_TASK else (PLANT, 0)
        self.bay = int(self.plant.split("-P")[1]) - 1
        if station is None and task_spec == PICK_TASK:
            station = self.stations.get(self.plant)
        if station is not None and (task_spec != PICK_TASK or station["plant"] != self.plant):
            raise ValueError("Station calibration must match the current picking task and plant")
        self.station = None
        if task_spec == PICK_TASK:
            self.station = dict(station) if station is not None else station_for(self.root, self.plant)
        if self.station:
            self.station["basket_collider"] = self.basket_collider
        self.scene = build_robotics_bundle(
            {
                "type": "isaac_greenhouse",
                "asset_root": str(self.root),
                "plant": self.plant,
                "station": self.station,
                "use_g20": True,
                "control_hz": (station or {}).get("probe_control_hz", 120)
                if (station or {}).get("physics_variant") in ("compliant_probe","load_dependent_probe") else 120,
                "tolerance_rad": 0.025,
            },
            side=ArmSide.RIGHT,
        )
        robot = self.scene.workcell.robot
        initial = robot.view.get_dof_positions().clone()
        elbow = self.scene.arm.native[3]
        # Keep the original commissioned poses for the first seed of each plant.
        variant = bool(self.station and reset_index > 0)
        elbow_offset = rng.uniform(-0.025, 0.025) if variant else 0.0
        initial[0, elbow] += elbow_offset if self.station else rng.uniform(0.055, 0.095)
        robot.view.set_dof_positions(initial, robot.index)
        robot.view.set_dof_velocities(torch.zeros_like(initial), robot.index)
        self.scene.targets = initial[0, robot.slots].clone()
        robot.command(self.scene.targets)
        offset = rng.uniform(-0.012, 0.012) if variant or not self.station else 0.0
        if self.station:
            for _ in range(8):
                obs = self.scene.step()
            if not bool(obs["attached"].all()) or not all(
                bool(v.isfinite().all()) for v in obs.values()
            ):
                raise RuntimeError("Unstable picking station on reset")
            self.parked = True
        if self.sensor == "rtx":
            self.camera = SurveyCamera(self.scene, offset, self.station)
        else:
            from backends.linkbot_mesh_camera import MeshCamera

            camera_factory = MeshCamera
            if self.sensor == "warp":
                from backends.linkbot_cuda_camera import CudaCamera
                camera_factory = CudaCamera
            self.camera = camera_factory(
                self.scene,
                offset,
                self.station["site"] if self.station else SITE,
                self.plant,
                self.station,
            )
        from backends.pick_basket import organ_records

        records = organ_records(self.root)
        self.maturity = {
            k: v["maturity"]
            for k, v in records.items()
            if v["kind"] == "Fruit" and v["plant"] == self.plant
        }
        from pxr import Usd, UsdGeom

        stage = self.scene.workcell.sim.stage
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        self.width_mm = {}
        for key in self.maturity:
            body = stage.GetPrimAtPath("/World/Crop/Context/SimFruit/" + key)
            berry = next(
                p
                for p in Usd.PrimRange(body)
                if p.IsA(UsdGeom.Mesh) and p.GetName().startswith("Berry_")
            )
            size = cache.ComputeWorldBound(berry).ComputeAlignedRange().GetSize()
            self.width_mm[key] = 500 * (size[0] + size[1])
        if self.station:
            from backends.pick_basket_score import NativePickObserver

            self.scene.pick_observer = NativePickObserver(
                self.scene,
                self.station,
                self.maturity,
                {k: w / 2000 for k, w in self.width_mm.items()},
            )
        self.grasp_geometry = json.loads(
            (self.root / "results/field/960/motion.json").read_text()
        )
        self.scene.ports_for("left")
        self.start_observations(float(os.environ.get("LINKBOT_CAMERA_HZ", "4")))
        self.start_elbow = self.scene.arm.get_state(ArmSide.RIGHT).joint_positions_rad[
            3
        ]
        self.parking_error = None
        if task_spec == WRIST_TASK:
            joints = list(self.scene.arm.get_state(ArmSide.RIGHT).joint_positions_rad)
            # Sample a reachable goal near the released posture. Only its Cartesian pose is public.
            joints[0] += rng.choice((-1, 1)) * rng.uniform(0.055, 0.095)
            joints[3] -= rng.uniform(0.045, 0.070)
            self.goal_pose = self.arm_fk(joints)["wrist_pose"]
        return {"station": self.plant, "camera": self.sensor, "backend": "isaac_lab",
                **self.scene.physics_info}

    def scene_signature(self):
        data = [self.start_elbow, list(self.camera.pose(0).ExtractTranslation())]
        if self.station:
            data.extend([self.plant, self.archive_sha, self.station, self.sensor])
            if self.fixed_camera:
                data.extend([self.scene.g20.mapping_id, self.scene.workcell.robot.home.tolist()])
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    def steps_used(self):
        return self.scene.steps // self.scene.workcell.substeps

    def public_primitives(self):
        def bind(name):
            fn = getattr(self, name)

            def call(*args, **kwargs):
                if self.scene is None and name != "get_task_context":
                    return {"ok": False, "detail_code": "episode_not_initialized"}
                try:
                    return fn(*args, **kwargs)
                except (TypeError, ValueError) as exc:
                    return {
                        "ok": False,
                        "detail_code": "invalid_request",
                        "message": str(exc),
                    }
                except RuntimeError as exc:
                    from backends.isaac_greenhouse import ProtectiveStop
                    from local_arm_can.trajectory import TrajectoryError

                    if isinstance(exc, ProtectiveStop):
                        return {"ok": False, "detail_code": "protective_stop", "reason": str(exc)}

                    if isinstance(exc, TrajectoryError):
                        return {
                            "ok": False,
                            "detail_code": "path_ik_failed",
                            "message": str(exc),
                        }
                    raise

            return call

        return {name: bind(name) for name in LINKBOT_PRIMITIVES}

    def rpc_primitives(self):
        """Keep compatibility replies for older survey clients outside the RSI allowlist."""

        def unsupported(*args, **kwargs):
            return {"ok": False, "detail_code": "unsupported_at_fixed_survey_station"}

        native = self.public_primitives()
        # Private transport for the host's bounded skill. Never expose this to sandbox programs.
        extra = {}
        if getattr(self, "fixed_camera", False) and os.environ.get("RSI_STATION_SKILLS") == "2":
            from backends.greenhouse_contact import local_window
            extra["station_contact_v2"] = lambda **params: local_window(native, **params)
        return {
            **extra,
            **dict.fromkeys(PUBLIC_PRIMITIVE_NAMES - native.keys(), unsupported),
            **native,
        }

    def get_task_context(self):
        context = self.task_spec.as_dict()
        if getattr(self, "fixed_camera", False):
            from local_arm_can.advanced_controller import CAN_COMMAND_PERIOD
            context["sensors"] = {
                "camera": ["front"], "resolution_xy": [640, 512],
                "camera_history_hz": self.scene.rate / self.sample_period,
                "sdk_hz": self.scene.rate, "arms": ["left", "right"], "hand": "G20",
                "hand_mapping": self.scene.g20.mapping_id,
                "hand_logical_indices": [c.logical_index for c in self.scene.g20.channels],
                "arm_trajectory_hz": 1/self.scene.trajectory_period, "arm_can_hz": 1/CAN_COMMAND_PERIOD,
                "tactile": "five simulated pad interval mean force magnitudes in N per hand",
                "wrist_pose": "encoder FK", "wrist_force_sensor": False,
            }
        if self.goal_pose is not None:
            context["target_pose"] = self.goal_pose
        if getattr(self, "station", None):
            if getattr(self,"grasp_geometry",None):
                context["hand_calibration"] = {
                    "reference_contact_center_palm_m": self.grasp_geometry["contact_center_palm"],
                    "thumb_normal_palm": self.grasp_geometry["thumb_normal_palm"],
                }
            context["basket"] = dict(
                rim_center_world_m=[
                    *self.station["basket"],
                    self.station["basket_rim_m"],
                ],
                floor_z_m=self.station["basket_floor_m"],
                inner_size_xy_m=self.station["basket_inner_m"],
            )
            context.update(
                target_zones=[self.plant],
                basket_center_xy_m=self.station["basket"],
                basket_inner_m=self.station["basket_inner_m"],
                basket_floor_z_m=self.station["basket_floor_m"],
                basket_rim_z_m=self.station["basket_rim_m"],
            )
        return context

    def get_robot_state(self):
        arm = self.scene.arm.get_state(ArmSide.RIGHT)
        return {
            "location": self.plant,
            "bay_index": self.bay,
            "arm_rad": list(arm.joint_positions_rad),
            "wrist_xyz_m": self.arm_state()["wrist_pose"]["position_m"],
            "survey_pose_reached": self.parked,
        }

    def list_zones(self):
        return {"zones": [self.plant], "bay_indices": [self.bay], "fixed_base": True}

    def _at_survey_pose(self):
        arm = self.scene.arm
        self.parking_error = float(
            (arm.angles() - self.scene.workcell.robot.home[arm.target]).abs().max()
        )
        return self.parking_error <= self.scene.tolerance

    def navigate_to_zone(self, zone_id, bay_index=None):
        if zone_id != self.plant or (bay_index is not None and bay_index != self.bay):
            return {"ok": False, "detail_code": "outside_fixed_workcell"}
        if not self._at_survey_pose():
            # A return from the basket is a full joint trajectory. Use the
            # same measured move and deadline as the public home command.
            result = self.safe_retract(side="right")
            if not result["ok"]:
                self.parked = self._at_survey_pose()
                return {**result, "max_joint_error_rad": self.parking_error}
        self.parked = self._at_survey_pose()
        return {
            "ok": self.parked,
            "detail_code": None if self.parked else "arm_not_parked",
            "max_joint_error_rad": self.parking_error,
        }

    def scan_zone(self, zone_id, min_ripeness=0.65, max_results=12):
        if zone_id != self.plant or (not self.station and not self.parked):
            return {"ok": False, "detail_code": "arm_not_at_survey_pose"}
        self.scene.step()
        info, detections = self._expose("front", detect=True)
        self.seen = {}
        self.confirmed = self.confirmed_id = None
        self.scan_ns = self.scene.clock.monotonic_ns()
        self.epoch += 1
        rows = []
        for i, d in enumerate(detections):
            # Hue from red-mask RGB pixels in OpenCV's [0,180) hue convention.
            red_score = estimated_ripeness(d)
            if red_score < min_ripeness or len(rows) >= max_results:
                continue
            token = f"observation_{self.epoch}_{i}"
            self.seen[token] = d
            rows.append(
                {
                    "tomato_id": token,
                    "cluster_id": token,
                    "bay_index": self.bay,
                    "estimated_diameter_mm": 2000 * d["radius"],
                    "estimated_ripeness": red_score,
                    "observed_defect": None,
                    "center_world_m": d["center"],
                }
            )
        return {"ok": True, "tomatoes": rows, "total_matching_in_view": len(rows),
                "frame_id": info["frame_id"], "sample_ns": info["sample_ns"]}

    def inspect_cluster(self, cluster_id, viewpoint="front"):
        if viewpoint != "front":
            raise ValueError("Only the fixed front RGB-D camera is available")
        if cluster_id not in self.seen:
            return {"ok": False, "detail_code": "unknown_detection_or_view"}
        self.scene.step()
        info, ds = self._expose(viewpoint, detect=True)
        center = self.seen[cluster_id]["center"]
        nearest = min(ds, key=lambda d: math.dist(d["center"], center), default=None)
        if nearest is None or math.dist(nearest["center"], center) > MATCH_M:
            self.confirmed = self.confirmed_id = None
            return {"ok": False, "detail_code": "second_view_lost", "frame_id": info["frame_id"],
                    "sample_ns": info["sample_ns"]}
        self.confirmed_id = cluster_id
        self.confirmed = nearest
        self.seen[cluster_id] = nearest
        return {
            "ok": True,
            "tomato_id": cluster_id,
            "frame_id": info["frame_id"], "sample_ns": info["sample_ns"],
            "center_world_m": nearest["center"],
            "estimated_ripeness": estimated_ripeness(nearest),
            "estimated_diameter_mm": 2000 * nearest["radius"],
        }

    def capture_keyframe(self, label="view"):
        if not self.frames or self.frames[self.frame_sequence][0]["physics_step"] != self.scene.steps:
            self._expose(self.viewpoint, detect=False, shift=self.view_offset)
        return png(self.frame)

    def evaluate_oracle(self):
        import numpy as np

        plant = self.scene.workcell.canopy.fracture
        metrics = {
            "plant": self.plant,
            "fruit_count": len(plant.keys),
            "physics_steps": self.scene.steps,
            "physics_sim_s": self.scene.steps * self.scene.workcell.sim.get_physics_dt(),
            "archive_sha256": self.archive_sha,
            "basket_collider": self.basket_collider if self.station else None,
            **self.scene.physics_info,
            "isaaclab": version("isaaclab"),
            "isaacsim": version("isaacsim"),
            "initial_elbow_rad": self.start_elbow,
            "max_parking_error_rad": self.parking_error,
            "camera": self.sensor,
            "camera_offset_m": self.camera.offset,
            "initial_state_signature": self.scene_signature(),
            "max_joint_limit_excess_rad": self.scene.max_joint_limit_excess_rad,
            "worst_joint_limit": self.scene.worst_joint_limit,
            "worst_limit_state": self.scene.worst_limit_state,
            "protective_stop": self.scene.protective_stop,
            "num_scan_candidates": len(self.seen),
        }
        if self.task_spec == WRIST_TASK:
            measured = self.scene.arm.get_state(ArmSide.RIGHT).ee_pose.as_dict()
            target = self.goal_pose
            distance = math.dist(measured["position_m"], target["position_m"])
            dot = abs(
                float(np.dot(measured["quaternion_wxyz"], target["quaternion_wxyz"]))
            )
            angle = math.degrees(2 * math.acos(min(1.0, dot)))
            metrics.update(
                position_error_m=distance,
                orientation_error_deg=angle,
                target_pose=target,
                measured_pose=measured,
            )
            success = (
                distance <= 0.005
                and angle <= 1.5
                and 0 < self.steps_used() <= self.task_spec.max_steps
            )
            return {
                "task_success": success,
                "detail_code": None if success else "wrist_goal_missed",
                "metrics": metrics,
            }
        if self.task_spec == PICK_TASK:
            observer = self.scene.pick_observer
            # Judge events count only steps after installation of the observer.
            # Keep this host metadata out of the live control and camera interfaces.
            metrics["observer_start_tick"] = self.steps_used() - observer.score.tick
            signals = observer.score.feedback()
            links = self.scene.workcell.robot.view
            transforms = links.get_link_transforms()[0, :, :3].cpu().numpy()
            hand_points = [p.tolist() for name,p in zip(links.shared_metatype.link_names, transforms)
                           if "_hand_" in name]
            fruit_state = observer.last_fruit_state
            state_hash = None
            if fruit_state is not None:
                poses, attached = fruit_state
                # Quantise positions (m) and quaternion components at 1e-5 for replay diagnostics.
                canonical = sorted(zip(plant.keys, np.round(poses, 5).tolist(), attached))
                state_hash = hashlib.sha256(json.dumps(canonical).encode()).hexdigest()[:16]
            return {
                "task_success": signals["ripe_placed"] > 0,
                "detail_code": None
                if signals["ripe_placed"]
                else "ripe_fruit_not_in_basket",
                "milestones": signals,
                "fruit_evidence": observer.score.fruit_evidence(),
                "hand_points": hand_points,
                "hand_fruit_contacts": observer.last_hand_contacts,
                "replay_fruit_centers": dict(zip(plant.keys, poses[:, :3].tolist())) if fruit_state is not None else {},
                "fruit_state_signature": state_hash,
                "material_priors": getattr(self.scene.workcell, "fruit_materials", {}),
                "load_interpretation": "Sum of normal contact impulses per SDK interval (N). Absolute axial and radial projections use the rotating core-to-pedicel anchor. Damage is uncalibrated.",
                "progress": signals["ripe_stage"] / 4,
                "metrics": {**metrics, **signals},
            }
        if self.confirmed is None:
            return {
                "task_success": False,
                "detail_code": "target_not_confirmed",
                "failing_primitive": "inspect_cluster",
                "metrics": metrics,
            }
        xyz = plant.fruit.get_transforms()[:, :3].cpu().numpy()
        dist = np.linalg.norm(xyz - self.confirmed["center"], axis=1)
        i = int(np.argmin(dist))
        key = list(plant.keys)[i]
        metrics.update(
            target=key,
            reference_diameter_mm=self.width_mm[key],
            center_error_m=float(dist[i]),
            maturity=self.maturity[key],
            observed_diameter_mm=2000 * self.confirmed["radius"],
        )
        success = (
            self.parked
            and dist[i] <= MATCH_M
            and bool(plant.active[i])
            and self.maturity[key] in ("Red", "Deep red")
            and metrics["observed_diameter_mm"] >= 50
            and self.width_mm[key] >= 50
            and self.steps_used() <= STATION_TASK.max_steps
        )
        return {
            "task_success": bool(success),
            "detail_code": None if success else "incorrect_localization",
            "metrics": metrics,
        }

    def close(self):
        if self.scene is not None:
            self.scene.sample_sensors = None
        if self.camera is not None:
            self.camera.close()
            self.camera = None
        if self.scene is not None:
            if getattr(self.scene, "pick_observer", None):
                self.scene.pick_observer.subscription = None
                self.scene.pick_observer = None
            self.scene.close()
            self.scene = None
