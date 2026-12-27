"""Joint-space LinkAgent backend for the fixed LinkBot/L20 greenhouse workcell."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

from module.robotics.control import ControlLeaseManager
from module.robotics.g20_calibrated import CalibratedG20Mapper
from module.sim.ports import InvalidSimulationState
from module.robotics.ports import FKResult, HandSession, IKResult, LinearMoveCommand
from proto import (
    ArmSide,
    ArmState,
    CommandResult,
    ExecutionHandle,
    ExecutionState,
    FingerTactile,
    HandState,
    HandSynergy,
    Pose,
    StateStamp,
    TactileFrame,
)

CALIBRATION = (
    Path(__file__).resolve().parents[1]
    / "config/robotics/g20_motion_calibration_20260726.json"
)
DIGITS = ("thumb", "index", "middle", "ring", "little")


class ProtectiveStop(RuntimeError):
    """A measured joint crossed its physical stop. A fresh work order must rearm it."""


def check_native_state(observation, joint_names=()):
    import numpy as np

    # The released LinkBot has bounded joints (all within a single revolution).
    # Two full turns allow generous solver overshoot and still catch divergence.
    joints = observation["joints"].detach().cpu().numpy()
    invalid = ~np.isfinite(joints) | (np.abs(joints) > 4 * np.pi)
    if invalid.any():
        index = int(np.flatnonzero(invalid[0])[0])
        label = joint_names[index] if index < len(joint_names) else str(index)
        raise InvalidSimulationState(f"Native LinkBot joint state diverged at {label}: {joints[0,index]:.5g}")
    poses = observation["fruit_poses"].detach().cpu().numpy()
    if not np.isfinite(poses).all() or np.any(np.sum(poses[:, 3:] ** 2, axis=1) < 1e-12):
        raise InvalidSimulationState("Native fruit body transform diverged")
    return joints[0]


class SimulationClock:
    def __init__(self, scene):
        self.scene = scene

    def monotonic_ns(self):
        return round(self.scene.steps * 1_000_000_000 * self.scene.workcell.sim.get_physics_dt())

    def sleep(self, seconds):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("sleep duration must be finite and nonnegative")
        for _ in range(math.ceil(seconds * self.scene.rate - 1e-12)):
            self.scene.step()


@dataclass
class Motion:
    command: object
    lease: object
    start: object
    goal: object
    submitted: int
    duration: float
    times: tuple = ()
    samples: object = None
    progress: float = 0.0
    hold_bias: object = None
    can_hold: bool = False


class JointPort:
    def __init__(self, scene, side, names):
        self.scene, self.side, self.names = scene, side, tuple(names)
        robot = scene.workcell.robot
        self.native = [robot.names.index(name) for name in names]
        self.target = [robot.active.index(name) for name in names]
        self.motion = None
        self.requests = {}
        self.results = {}
        self.closed = False
        self.stopped = False

    def check(self, side):
        if self.closed or self.scene.closed:
            raise RuntimeError("Isaac workcell is closed")
        if side != self.side:
            raise ValueError("command or state request is for the wrong side")

    def angles(self):
        return self.scene.workcell.robot.view.get_dof_positions()[0, self.native]

    def velocities(self):
        return self.scene.workcell.robot.view.get_dof_velocities()[0, self.native]

    def existing_handle(self, lease, cmd):
        self.check(cmd.side)
        if getattr(self.scene, "protective_stop", None):
            raise ProtectiveStop(self.scene.protective_stop)
        self.scene.leases.validate(lease, side=self.side)
        if self.stopped:
            raise RuntimeError("port is stopped")
        old = self.requests.get(cmd.command_id)
        if old is not None:
            if old[:2] != (lease, cmd):
                raise ValueError("command_id already used for a different request")
            return old[2]
        return None

    def submit(
        self,
        lease,
        cmd,
        positions,
        *,
        speed=None,
        acceleration=None,
        path=None,
        fixed_duration=False,
    ):
        prior = self.existing_handle(lease, cmd)
        if prior is not None:
            return prior
        import torch

        robot = self.scene.workcell.robot
        goal = torch.as_tensor(positions, dtype=robot.home.dtype, device=robot.device)
        if goal.shape != robot.home[self.target].shape or not torch.isfinite(goal).all():
            raise ValueError("Expected one finite setpoint per joint")
        if (
            (goal < robot.lower[self.target]) | (goal > robot.upper[self.target])
        ).any():
            raise ValueError("target exceeds a joint limit on the supplied asset")
        path_scale = 1.0
        if path:
            import numpy as np
            from local_arm_can.advanced_controller import MAX_SAMPLE_STEP

            self.validate_samples(self.angles().tolist(), (s.positions for s in path), MAX_SAMPLE_STEP)
            peak = np.max(np.abs([sample.velocities for sample in path]), axis=0)
            path_scale = max(1.0, float(np.max(peak / self.speed_limits)))
            if fixed_duration and path_scale > 1.000001:
                raise ValueError("fixed_duration_exceeds_joint_speed_limit")
            if path_scale * path[-1].time > cmd.timeout_s:
                raise ValueError("velocity_limited_path_exceeds_deadline")
        if self.motion:
            self.finish(ExecutionState.CANCELLED, "superseded by new setpoint")
        start = self.scene.targets[self.target].clone()
        distance = float((goal - start).abs().max())
        duration = (
            0
            if speed is None
            else max(1.5 * distance / speed, math.sqrt(6 * distance / acceleration))
        )
        now = self.scene.clock.monotonic_ns()
        self.motion = Motion(cmd, lease, start, goal, now, duration)
        if path:
            if getattr(self.scene, "vendor_timing", False):
                from local_arm_can.advanced_controller import CAN_COMMAND_PERIOD

                sent = [path[0]]
                for sample in path[1:-1]:
                    if (sample.time-sent[-1].time)*path_scale >= CAN_COMMAND_PERIOD-1e-9:
                        sent.append(sample)
                if len(path)>1:
                    sent.append(path[-1])
                path = sent
                self.motion.can_hold = True
            self.motion.times = tuple(sample.time * path_scale for sample in path)
            self.motion.duration = self.motion.times[-1]
            self.motion.samples = goal.new_tensor([sample.positions for sample in path])
        handle = ExecutionHandle(
            cmd.command_id, lease.owner_id, ExecutionState.RUNNING, now
        )
        self.requests[cmd.command_id] = (lease, cmd, handle)
        self.results[cmd.command_id] = CommandResult(
            cmd.command_id, ExecutionState.RUNNING, started_monotonic_ns=now
        )
        return handle

    def finish(self, state, reason):
        m = self.motion
        result = CommandResult(
            m.command.command_id,
            state,
            reason,
            started_monotonic_ns=m.submitted,
            finished_monotonic_ns=self.scene.clock.monotonic_ns(),
        )
        self.results[result.command_id] = result
        self.motion = None
        return result

    def freeze(self):
        self.scene.targets[self.target] = self.angles().clamp(
            self.scene.workcell.robot.lower[self.target],
            self.scene.workcell.robot.upper[self.target],
        )
        if self.motion:
            self.finish(ExecutionState.CANCELLED, "hold current measured position")

    def before_step(self):
        m = self.motion
        if m is None:
            return
        if self.scene.leases.active(self.side) != m.lease:
            self.freeze()
            return
        elapsed = (self.scene.clock.monotonic_ns() - m.submitted) * 1e-9
        if elapsed + 1e-10 >= m.command.timeout_s:
            self.finish(ExecutionState.TIMED_OUT, "joint tracking deadline")
            self.freeze()
            return
        if m.times:
            if isinstance(m.command, LinearMoveCommand):
                # Advance the reference only as the articulation follows it. A lagging
                # joint otherwise cuts corners while the Cartesian reference advances.
                lag = float(
                    (self.scene.targets[self.target] - self.angles()).abs().max()
                )
                fraction = 0.006 / max(0.006, lag)
                m.progress = min(m.duration, m.progress + fraction / self.scene.rate)
            else:
                m.progress = min(m.duration, elapsed + 1 / self.scene.rate)
            t = m.progress
            if m.can_hold:
                self.scene.targets[self.target] = m.samples[max(0,bisect_right(m.times,t+1e-9)-1)]
                return
            j = bisect_left(m.times, t)
            if j == 0:
                self.scene.targets[self.target] = m.samples[0]
            else:
                w = (t - m.times[j - 1]) / (m.times[j] - m.times[j - 1])
                self.scene.targets[self.target] = m.samples[j - 1].lerp(m.samples[j], w)
            return
        u = (
            min(1.0, (elapsed + 1 / self.scene.rate) / m.duration)
            if m.duration
            else 1.0
        )
        self.scene.targets[self.target] = m.start + (u * u * (3 - 2 * u)) * (
            m.goal - m.start
        )

    def after_step(self):
        m = self.motion
        if m is None:
            return
        elapsed = (self.scene.clock.monotonic_ns() - m.submitted) * 1e-9
        # Tracking is checked on measured joints; force or position limits may prevent arrival.
        if (
            m.duration <= elapsed <= m.command.timeout_s + 1e-10
            and self.scene.leases.active(self.side) == m.lease
            and (m.goal - self.angles()).abs().max() <= self.scene.tolerance
            and (not m.times or m.progress >= m.duration - 1e-9)
            and self.endpoint_reached(m.command)
        ):
            self.finish(ExecutionState.SUCCEEDED, "measured joint target reached")
        elif elapsed + 1e-10 >= m.command.timeout_s:
            self.finish(ExecutionState.TIMED_OUT, "joint tracking deadline")
            self.freeze()

    def endpoint_reached(self, command):
        return True

    def get_result(self, command_id):
        return self.results[command_id]

    def cancel(self, lease, command_id):
        self.check(self.side)
        self.scene.leases.validate(lease, side=self.side)
        if self.requests[command_id][0] != lease:
            raise ValueError("command belongs to another lease")
        if self.motion and self.motion.command.command_id == command_id:
            self.freeze()
        return self.results[command_id]

    def emergency_stop(self, side, reason):
        self.check(side)
        for port in self.scene.ports[self.side][:2]:
            port.freeze()
            port.stopped = True
        self.scene.leases.revoke(side)
        return CommandResult("isaac-estop", ExecutionState.SUCCEEDED, reason)

    def close(self):
        if not self.closed:
            self.freeze()
            self.closed = True


class ArmPort(JointPort):
    @staticmethod
    def validate_samples(initial, samples, maximum):
        previous = initial
        for q in samples:
            delta = max(abs(a-b) for a,b in zip(q, previous, strict=True))
            if delta > maximum:
                raise ValueError(f"trajectory sample exceeds {maximum:.3f} rad SDK step limit (requested {delta:.4f})")
            previous = q

    def get_state(self, side):
        self.check(side)
        view = self.scene.workcell.robot.view
        link = self.wrist
        pose = view.get_link_transforms()[0, link].tolist()
        import numpy as np
        from scipy.spatial.transform import Rotation

        twist = view.get_link_velocities()[0, link].cpu().numpy().copy()
        # PhysX reports linear velocity at the COM. Publish velocity at the wrist frame origin.
        offset = Rotation.from_quat(pose[3:]).apply(
            view.get_coms()[0, link, :3].cpu().numpy()
        )
        twist[:3] -= np.cross(twist[3:], offset)
        return ArmState(
            side,
            self.angles().tolist(),
            self.velocities().tolist(),
            Pose(pose[:3], [pose[6], *pose[3:6]], "world"),
            self.scene.stamp(),
            ee_twist=twist.tolist(),
            enabled=not self.stopped,
            run_state="moving" if self.motion else "holding",
        )

    def before_step(self):
        super().before_step()
        m = self.motion
        if m is None or (m.times and m.progress < m.duration):
            return
        # Bounded outer position servo for static drive/tracking error. This only
        # changes a drive setpoint, so physical contacts and motor limits still act.
        if m.hold_bias is None:
            m.hold_bias = m.goal.new_zeros(m.goal.shape)
        if float(self.velocities().abs().max()) <= 0.15:
            error = m.goal - self.angles()
            m.hold_bias = (m.hold_bias + error * (5.0 / self.scene.rate)).clamp(
                -0.025, 0.025
            )
        robot = self.scene.workcell.robot
        self.scene.targets[self.target] = (m.goal + m.hold_bias).clamp(
            robot.lower[self.target], robot.upper[self.target]
        )

    def endpoint_reached(self, command):
        target = getattr(command, "target_pose", None)
        if target is None:
            target = self.kin.forward(command.joint_positions_rad)
        actual = self.get_state(self.side).ee_pose
        dot = abs(
            sum(a * b for a, b in zip(actual.quaternion_wxyz, target.quaternion_wxyz))
        )
        return (
            max(abs(v) for v in self.velocities().tolist()) <= 0.05
            and math.dist(actual.position_m, target.position_m) <= 0.003
            and 2 * math.acos(min(1.0, dot)) <= 0.025
        )

    def move_joint(self, lease, command):
        prior = self.existing_handle(lease, command)
        if prior is not None:
            return prior
        path = self.kin.joint_path(
            command.joint_positions_rad,
            command.speed,
            command.acceleration,
            command.timeout_s,
        )
        return self.submit(lease, command, command.joint_positions_rad, path=path)

    def fk(self, side, joint_positions_rad):
        self.check(side)
        return FKResult(True, self.kin.forward(joint_positions_rad))

    def ik(self, side, target_pose, seed_joint_positions_rad):
        self.check(side)
        try:
            return IKResult(True, self.kin.solve(target_pose, seed_joint_positions_rad))
        except ValueError as exc:
            return IKResult(False, (), str(exc))

    def move_pose(self, lease, command):
        prior = self.existing_handle(lease, command)
        if prior is not None:
            return prior
        goal = self.kin.solve(command.target_pose, self.angles().tolist())
        path = self.kin.joint_path(
            goal, command.speed, command.acceleration, command.timeout_s
        )
        return self.submit(lease, command, goal, path=path)

    def move_linear(self, lease, command):
        prior = self.existing_handle(lease, command)
        if prior is not None:
            return prior
        path = self.kin.linear_path(
            command.target_pose, command.speed, command.acceleration, command.timeout_s
        )
        return self.submit(lease, command, path[-1].positions, path=path)

    def follow_pose(self, lease, command):
        from local_arm_can.advanced_controller import MAX_SAMPLE_STEP

        prior = self.existing_handle(lease, command)
        if prior is not None:
            return prior
        initial = self.angles().tolist()
        goal = self.kin.solve(command.target_pose, initial)
        self.validate_samples(initial, [goal], MAX_SAMPLE_STEP)
        return self.submit(lease, command, goal)


class G20Shell:
    """Convert between G20 encoder coordinates and the retained shell's joint zeros."""

    def __init__(self, mapper, right_open_pose):
        self.mapper = mapper
        self.offsets = {}
        for side in (ArmSide.RIGHT, ArmSide.LEFT):
            # The six yaw/roll encoder zeros are inferred. Register the open
            # thumb to the asset's open pose and parallel fingers to CAD zero.
            # Keep the SDK's signed angular increments and all flexion angles.
            sign = 1 if side == ArmSide.RIGHT else -1
            opened = mapper.to_sim_independent(side, HandSynergy(0, 0, 0))
            offsets = []
            for c, angle in zip(mapper.channels, opened):
                if c.kind == "flexion":
                    offsets.append(0.0)
                    continue
                neutral = right_open_pose["right_hand_" + c.joint] if c.joint.startswith("thumb") else 0.0
                offsets.append(sign * neutral - angle)
            self.offsets[side] = tuple(offsets)

    def drive(self, side, raw):
        angles = self.mapper.from_g20_joint_positions(side, raw)
        return tuple(q + d for q, d in zip(angles, self.offsets[side]))

    def feedback(self, side, measured):
        angles = [q - d for q, d in zip(measured, self.offsets[side], strict=True)]
        return self.mapper.encode_feedback(side, angles)


class HandPort(JointPort):
    read_only = False
    target_raw = None

    def freeze(self):
        super().freeze()
        self.target_raw = None

    def open(self, *, read_only):
        self.check(self.side)
        if self.motion and read_only:
            self.freeze()
        self.read_only = read_only
        return HandSession(self.side, read_only, self.scene.clock.monotonic_ns())

    def get_state(self, side):
        self.check(side)
        q = tuple(self.angles().tolist())
        mapper = getattr(self.scene, "g20", None)
        if mapper:
            measured = self.scene.hand_mount.feedback(side, q)
            requested = self.target_raw or self.scene.hand_mount.feedback(
                side, self.scene.targets[self.target].tolist()
            )
            actual = mapper.from_g20_state(side, measured)
            wanted = mapper.from_g20_state(side, requested)
            return HandState(
                side, actual, wanted,
                tuple(a - b for a, b in zip(wanted.as_tuple(), actual.as_tuple())),
                self.scene.stamp(),
                logical_raw=measured,
                joint_positions_rad=mapper.from_g20_joint_positions(side, measured),
                target_joint_positions_rad=mapper.from_g20_joint_positions(side, requested),
            )
        target = tuple(self.scene.targets[self.target].tolist())

        def synergy(values):
            # Legacy summary only. Compute mean flexion within L20 model limits;
            # the full 16-channel measured state remains the authoritative feedback.
            flexion = [
                min(1.0, max(0.0, (values[i] - lo) / (hi - lo)))
                for i, lo, hi in self.flexion_ranges
            ]
            return HandSynergy(sum(flexion) / len(flexion), 0.0, 0.0)

        actual, wanted = synergy(q), synergy(target)
        return HandState(
            side,
            actual,
            wanted,
            tuple(a - b for a, b in zip(wanted.as_tuple(), actual.as_tuple())),
            self.scene.stamp(),
            joint_positions_rad=q,
            joint_velocities_rad_s=self.velocities().tolist(),
            target_joint_positions_rad=target,
        )

    def command_joint_positions(self, lease, command):
        if self.read_only:
            raise RuntimeError("hand session is read-only")
        mapper = getattr(self.scene, "g20", None)
        if mapper:
            prior = self.existing_handle(lease, command)
            if prior is not None:
                return prior
            raw = mapper.to_g20_joint_positions(self.side, command.joint_positions_rad)
            angles = self.scene.hand_mount.drive(self.side, raw)
            robot = self.scene.workcell.robot
            # Open G20 fingertips can meet the shell stops before the encoder goal.
            drive = robot.home.new_tensor(angles).clamp(
                robot.lower[self.target], robot.upper[self.target]
            )
            handle = self.submit(lease, command, drive)
            self.target_raw = raw
            return handle
        return self.submit(lease, command, command.joint_positions_rad)

    def endpoint_reached(self, command):
        if not getattr(self.scene, "g20", None):
            return True
        # The caller sees quantized encoders. Native tracking alone can report
        # arrival one tick before the SDK-visible angles are within tolerance.
        actual = self.get_state(self.side).joint_positions_rad
        return all(
            abs(q - goal) <= self.scene.tolerance
            for q, goal in zip(actual, command.joint_positions_rad)
        )

    def write_position_setpoint(self, lease, command):
        """Latch the absolute setpoint; contact can prevent full travel."""
        handle = self.command_joint_positions(lease, command)
        if self.motion and self.motion.command.command_id == command.command_id:
            self.scene.targets[self.target] = self.motion.goal
            self.finish(ExecutionState.SUCCEEDED, "position setpoint accepted")
        return self.get_result(handle.command_id)

    def command_synergy(self, lease, command):
        raise NotImplementedError(
            "Use 16 joint angles for independent hand control"
        )

    def hold(self, lease, side):
        self.check(side)
        self.scene.leases.validate(lease, side=side)
        if self.read_only:
            raise RuntimeError("hand session is read-only")
        self.freeze()
        return CommandResult("isaac-hand-hold", ExecutionState.SUCCEEDED)

    def stop(self, lease, side, reason):
        self.hold(lease, side)
        return CommandResult("isaac-hand-stop", ExecutionState.SUCCEEDED, reason)


class PadContacts:
    """Control-interval force from full PhysX normal and friction-anchor impulses."""

    def __init__(self, scene, side):
        self.side = side
        import numpy as np
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, Sdf

        self.scene = scene
        self.impulses = np.zeros((5, 2))
        self.pairs = {}
        self.actor_path = PhysicsSchemaTools.intToSdfPath
        self.ids = {}
        for i, digit in enumerate(DIGITS):
            name = f"{side.value}_hand_{digit}_link{4 if i == 0 else 3}_pad"
            path = Sdf.Path(f"/World/Robot/{name}")
            if not scene.workcell.sim.stage.GetPrimAtPath(path):
                raise ValueError(f"Missing pad {path}")
            self.ids[PhysicsSchemaTools.sdfPathToInt(path)] = i
        self.subscription = (
            get_physx_simulation_interface().subscribe_full_contact_report_events(
                self._contact
            )
        )

    def _contact(self, headers, points, anchors):
        import numpy as np

        for h in headers:
            slots = [
                (self.ids[a], other)
                for a, other in ((h.actor0, h.actor1), (h.actor1, h.actor0))
                if a in self.ids
            ]
            if not slots:
                continue
            normal = sum(
                abs(np.dot(p.impulse, p.normal))
                for p in points[
                    h.contact_data_offset : h.contact_data_offset + h.num_contact_data
                ]
            )
            shear = sum(
                np.linalg.norm(a.impulse)
                for a in anchors[
                    h.friction_anchors_offset : h.friction_anchors_offset
                    + h.num_friction_anchors_data
                ]
            )
            for slot, other in slots:
                self.impulses[slot] += (normal, shear)
                if normal or shear:
                    key = (DIGITS[slot], str(self.actor_path(other)))
                    total = self.pairs.setdefault(key, np.zeros(2))
                    total += (normal, shear)

    def get_frame(self, side):
        self.scene.ports[self.side][1].check(side)
        now = self.scene.clock.monotonic_ns()
        fingers = []
        # The hardware frame requires a calibrated raw shear-direction code.
        # Publish simulated SI magnitudes, leaving this hardware validity flag false.
        for normal, shear in self.impulses * self.scene.rate:
            valid = self.scene.steps > 0 and 0 <= normal <= 20 and 0 <= shear <= 20
            fingers.append(
                FingerTactile(
                    normal if valid else None,
                    shear if valid else None,
                    force_sample_monotonic_ns=now,
                    force_valid=False,
                )
            )
        return TactileFrame(
            side,
            fingers,
            "isaac_physx_pad_impulses",
            "normal_shear_interval_mean",
            now,
            self.scene.steps,
        )

    def close(self):
        self.subscription = None


class GreenhouseBundle:
    """One native articulation with independent control leases and lazily opened side ports."""

    def __init__(self, side, root, plant, control_hz, tolerance, station=None, *, use_g20=False):
        from workcell import HarvestWorkcell

        self.side = ArmSide(side)
        self.closed = False
        self.steps = 0
        progress = os.environ.get("LINKAGENT_PHYSICS_PROGRESS")
        self.progress_file = Path(progress) if progress else None
        self.progress_station = plant
        self.next_progress_at = 0.0
        self.pick_observer = None
        self.rate = control_hz
        self.vendor_timing = use_g20
        self.g20 = CalibratedG20Mapper.from_file(CALIBRATION) if use_g20 else None
        self.hand_mount = None
        if self.g20:
            motion = json.loads((root / "results/field/960/motion.json").read_text())
            self.hand_mount = G20Shell(self.g20, motion["waypoints"][0][1])
        self.protective_stop = None
        from backends.linkbot_kinematics import OFFICIAL_SAMPLE_PERIOD
        self.trajectory_period = OFFICIAL_SAMPLE_PERIOD if self.vendor_timing else 1 / self.rate
        self.tolerance = tolerance
        self.clock = SimulationClock(self)
        self.leases = ControlLeaseManager(self.clock)
        mount = json.loads((root / "robot/fixture_mount.json").read_text())
        if station is None:
            self.workcell = HarvestWorkcell(
                plant, mount["base"], mount["mount_yaw_deg"], control_hz
            )
            if self.hand_mount:
                from backends.pick_basket import apply_home
                apply_home(self.workcell.robot, {}, self.hand_mount)
        elif station.get("kind") == "sorting":
            from backends.sorting_cell import SortingCell

            self.workcell = SortingCell(root, station, control_hz, self.hand_mount)
        else:
            from backends.pick_basket import make_workcell

            self.workcell = make_workcell(plant, station, control_hz, hand_mount=self.hand_mount)
        try:
            from pxr import PhysxSchema, UsdPhysics
            import torch
            robot = self.workcell.robot
            prim = next(p for p in self.workcell.sim.stage.Traverse() if p.IsA(UsdPhysics.Scene))
            solver = PhysxSchema.PhysxSceneAPI(prim)
            gpu_solver = bool(solver.GetEnableGPUDynamicsAttr().Get())
            device = robot.view.get_dof_positions().device
            sorting = (station or {}).get("kind") == "sorting"
            if sorting:
                # Rigid table fruit have no separate tissue or fracture kernels.
                fracture = tissue = None
            else:
                fracture = self.workcell.canopy.fracture.active.device
                tissue = self.workcell.canopy.history.k.device if self.workcell.canopy.history is not None else fracture
            requested = self.workcell.sim.cfg.device
            if requested.startswith("cuda") and (not gpu_solver or (not sorting and (tissue.type != "cuda" or tissue != fracture))):
                raise RuntimeError(f"GPU solver or crop kernels unavailable: {gpu_solver}, {tissue}, {fracture}")
            self.physics_info = dict(physics_device=requested, gpu_dynamics=gpu_solver,
                                     physics_variant=(station or {}).get("physics_variant", "sector_reference"),
                                     physics_hz=1.0 / self.workcell.sim.get_physics_dt(), sdk_hz=self.rate,
                                     solver_min_position_iterations=solver.GetMinPositionIterationCountAttr().Get(),
                                     solver_min_velocity_iterations=solver.GetMinVelocityIterationCountAttr().Get(),
                                     solver_max_velocity_iterations=solver.GetMaxVelocityIterationCountAttr().Get(),
                                     solver_position_iteration_cap=solver.GetMaxPositionIterationCountAttr().Get(),
                                     configured_max_depenetration_m_s=(station or {}).get("probe_max_depenetration_m_s"),
                                     state_readback_device=str(device), crop_compute_device=None if sorting else str(tissue),
                                     gpu_name=torch.cuda.get_device_name(requested) if requested.startswith('cuda') else None)
            self.native_limits = robot.view.get_dof_limits()[0].cpu().numpy()
            self.max_joint_limit_excess_rad = 0.0
            self.worst_joint_limit = None
            self.worst_limit_state = None
            self.targets = robot.home.clone()
            inventory = json.loads((root / "rebuilt/inventory.json").read_text())
            self.joint_parameters = json.loads(
                (root / "robot/parameters.json").read_text()
            )["joints"]
            self.gravity_axes = [i for i, n in enumerate(robot.active)
                                 if self.joint_parameters[n]["role"] == "arm"]
            self.gravity_dofs = [robot.slots[i] for i in self.gravity_axes]
            self.gravity_stiffness = self.targets.new_tensor([
                self.joint_parameters[robot.active[i]]["stiffness_nm_rad"] for i in self.gravity_axes
            ])
            self.rest = {row["name"]: row["pose"] for row in inventory["links"]}
            self.sample_sensors = None
            self.ports = {}
            self.arm, self.hand, self.tactile = self.ports_for(self.side)
            self.wrist = self.arm.wrist
        except BaseException:
            self.workcell.close()
            raise

    def ports_for(self, side):
        from backends.linkbot_kinematics import WristKinematics

        side = ArmSide(side)
        if side not in self.ports:
            robot = self.workcell.robot
            arm = ArmPort(
                self, side, [f"{side.value[0].upper()}{i}_Joint" for i in range(1, 8)]
            )
            arm.wrist = list(robot.view.shared_metatype.link_names).index(
                f"{side.value}_hand_base_link"
            )
            arm.speed_limits = [
                self.joint_parameters[name]["velocity_limit_rad_s"]
                for name in arm.names
            ]
            arm.kin = WristKinematics(arm, self.rest)
            channels = (self.g20 or CalibratedG20Mapper.from_file(CALIBRATION)).channels
            hand = HandPort(
                self, side, [f"{side.value}_hand_{c.joint}" for c in channels]
            )
            if self.g20:
                hand.target_raw = self.g20.to_g20_logical(side, HandSynergy(0, 0, 0))
            hand.flexion_ranges = [
                (
                    i,
                    float(robot.lower[hand.target[i]]),
                    float(robot.upper[hand.target[i]]),
                )
                for i, c in enumerate(channels)
                if c.kind == "flexion"
            ]
            self.ports[side] = arm, hand, PadContacts(self, side)
        return self.ports[side]

    def step(self):
        import numpy as np

        if self.closed:
            raise RuntimeError("Isaac workcell is closed")
        if self.protective_stop:
            raise ProtectiveStop(self.protective_stop)
        for arm, hand, tactile in self.ports.values():
            arm.before_step()
            hand.before_step()
            tactile.impulses.fill(0)
            tactile.pairs.clear()
        robot = self.workcell.robot
        gravity = robot.view.get_gravity_compensation_forces()[0, self.gravity_dofs]
        # Feed forward through the existing torque-limited drives. Keep the logical
        # SDK reference intact for the trajectory tracker and subsequent commands.
        drive = self.targets.clone()
        drive[self.gravity_axes] += gravity / self.gravity_stiffness
        try:
            observation = self.workcell.step(drive.clamp(robot.lower, robot.upper))
        except ValueError as exc:
            # The crop asset constructs rotations directly from PhysX transforms.
            if "zero norm quaternions" in str(exc).lower():
                raise InvalidSimulationState("Invalid native canopy body quaternion") from exc
            raise
        q = check_native_state(observation, robot.names)
        excess = np.maximum(self.native_limits[:, 0] - q, q - self.native_limits[:, 1])
        if self.vendor_timing:
            # A latched hand drive can keep forcing an obstruction even after the
            # arm command ends. End this episode at the first encoder overload.
            for arm, hand, _ in self.ports.values():
                channels = arm.native + hand.native
                joint = max(channels, key=excess.__getitem__)
                if excess[joint] > self.tolerance:
                    self.protective_stop = f"joint_stop_load:{robot.names[joint]}"
                    break
            if self.protective_stop:
                for arm, hand, _ in self.ports.values():
                    for port in (arm, hand):
                        if port.motion:
                            port.finish(ExecutionState.FAILED, self.protective_stop)
                        port.freeze()
        index = int(excess.argmax())
        if excess[index] > self.max_joint_limit_excess_rad:
            self.max_joint_limit_excess_rad = float(excess[index])
            self.worst_joint_limit = robot.names[index]
            self.worst_limit_state = {
                "physics_step": self.steps + self.workcell.substeps,
                "angle_rad": float(q[index]),
                "limits_rad": self.native_limits[index].tolist(),
                "commands": [port.motion.command.command_id for arm, hand, _ in self.ports.values()
                             for port in (arm, hand) if port.motion],
            }
        if self.pick_observer is not None:
            self.pick_observer.observe(observation)
        self.steps += self.workcell.substeps
        if self.progress_file and time.monotonic() >= self.next_progress_at:
            self.next_progress_at = time.monotonic() + 5.0
            live = dict(station=self.progress_station, physics_steps=self.steps,
                        sim_s=self.steps * self.workcell.sim.get_physics_dt(),
                        time=time.time(), pid=os.getpid(), **self.physics_info)
            for arm, _, _ in self.ports.values():
                motion = arm.motion
                if motion is None:
                    continue
                measured = arm.angles()
                joint_errors = (motion.goal - measured).abs()
                worst = int(joint_errors.argmax())
                live["arm_motion"] = dict(
                    side=arm.side.value, command=type(motion.command).__name__,
                    elapsed_s=(self.clock.monotonic_ns() - motion.submitted) / 1e9,
                    planned_s=motion.duration, timeout_s=motion.command.timeout_s,
                    largest_error_joint=arm.names[worst],
                    largest_goal_error_rad=float(joint_errors[worst]),
                )
                break
            tmp = self.progress_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(live))
            tmp.replace(self.progress_file)
        for arm, hand, _ in self.ports.values():
            arm.after_step()
            hand.after_step()
        if self.sample_sensors is not None:
            self.sample_sensors()
        if self.protective_stop:
            raise ProtectiveStop(self.protective_stop)
        return observation

    def reset(self):
        """Restore native episode state, invalidate leases and keep the clock monotonic."""
        if self.closed:
            raise RuntimeError("Isaac workcell is closed")
        for side, (arm, hand, tactile) in self.ports.items():
            for port in (arm, hand):
                if port.motion:
                    port.finish(ExecutionState.CANCELLED, "episode reset")
                port.stopped = False
            self.leases.revoke(side)
            if self.g20:
                hand.target_raw = self.g20.to_g20_logical(side, HandSynergy(0, 0, 0))
            tactile.impulses.fill(0)
            tactile.pairs.clear()
        observation = self.workcell.reset()
        if self.hand_mount and self.pick_observer is None:
            from backends.pick_basket import apply_home
            apply_home(self.workcell.robot, {}, self.hand_mount)
            observation = self.workcell.observation()
        self.protective_stop = None
        self.max_joint_limit_excess_rad = 0.0
        self.worst_joint_limit = None
        self.worst_limit_state = None
        if self.pick_observer is not None:
            self.pick_observer.reset()
        self.targets = self.workcell.robot.home.clone()
        return observation

    def stamp(self):
        now = self.clock.monotonic_ns()
        return StateStamp(self.steps, now, now)

    def task_component_overrides(self):
        return {}

    def verifier_context(self):
        return {"isaac_workcell": self.workcell}

    def close(self):
        if not self.closed:
            for side, (arm, hand, tactile) in self.ports.items():
                arm.close()
                hand.close()
                tactile.close()
                self.leases.revoke(side)
            self.workcell.close()
            self.leases.revoke(self.side)
            self.closed = True


def build_isaac_greenhouse_bundle(
    *,
    side,
    asset_root,
    plant="R02-P03",
    control_hz=60,
    tolerance_rad=0.035,
    station=None,
    use_g20=False,
):
    """Call after Isaac Lab AppLauncher has started, in a dedicated simulator process."""
    if type(control_hz) is not int or control_hz <= 0 or 960 % control_hz:
        raise ValueError("control_hz must be an integer divisor of 960")
    if not math.isfinite(tolerance_rad) or tolerance_rad <= 0:
        raise ValueError("tolerance_rad must be positive and finite")
    root = Path(asset_root).expanduser().resolve()
    robot = root / "robot"
    crop = root / "physics"
    if (
        not (robot / "LinkBot_Tomato.usdc").is_file()
        or not (crop / "hand_greenhouse.py").is_file()
    ):
        raise FileNotFoundError(
            f"Expected an extracted LinkBot_Greenhouse package in {root}"
        )
    for folder in (robot, crop):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    for name in (
        "robot",
        "workcell",
        "hand_greenhouse",
        "harvest_context",
        "greenhouse_robot",
    ):
        loaded = sys.modules.get(name)
        if loaded is not None and Path(loaded.__file__).resolve().parent not in (
            robot,
            crop,
        ):
            raise RuntimeError(
                f"Conflicting asset module {name}; launch in a fresh process"
            )
    for key, path in (
        ("LINKBOT_ASSET", robot / ("LinkBot_GPU.usdc" if os.environ.get("LINKBOT_PHYSICS_DEVICE", "cpu").startswith("cuda") else "LinkBot_Tomato.usdc")),
        ("LINKBOT_CROP", crop),
    ):
        if key in os.environ and Path(os.environ[key]).resolve() != path:
            raise ValueError(f"{key} points outside the requested release")
    return GreenhouseBundle(side, root, plant, control_hz, tolerance_rad, station, use_g20=use_g20)
