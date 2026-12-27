"""Time-aligned public camera, joint and contact measurements from the live workcell."""

import base64
from collections import OrderedDict, deque
import io
import math

import numpy as np
from PIL import Image

from proto.tomato_vision import CameraIntrinsics


def png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="PNG", compress_level=2)
    return stream.getvalue()


def calibration(depth, mat, focal):
    h, w = depth.shape
    k = CameraIntrinsics(w, h, focal, focal, (w - 1) / 2, (h - 1) / 2, "linkbot_survey")
    # USD stores row-vector poses looking down -Z. Optical axes are right, down, forward.
    optical = np.eye(4)
    optical[:3, :3] = mat[:3, :3].T @ np.diag([1., -1., -1.])
    optical[:3, 3] = mat[3, :3]
    return {"width": w, "height": h, "fx": k.fx_px, "fy": k.fy_px, "cx": k.cx_px, "cy": k.cy_px,
            "world_from_optical": optical.tolist(), "depth_unit": "m", "depth_type": "optical_z"}


class RobotObservations:
    def start_observations(self, hz):
        if not math.isfinite(hz) or not 0 < hz <= self.scene.rate:
            raise ValueError("Camera sampling rate must be positive and at most the SDK rate")
        self.frames = OrderedDict()
        self.reference_frame = None
        self.pad_history = {side: deque(maxlen=round(30 * self.scene.rate)) for side in ("right", "left")}
        self.viewpoint = "front"
        self.view_offset = 0.
        self.frame_sequence = 0
        self.sample_period = max(1, round(self.scene.rate / hz))
        self.next_exposure = self.scene.steps + self.scene.workcell.substeps
        self.scene.sample_sensors = self._sample_motion

    def _sample_motion(self):
        for side, history in self.pad_history.items():
            sample = self._pad_sample(side)
            history.append({k: sample[k] for k in ("sample_ns", "normal_n", "shear_n")})
        if self.station and self.scene.steps >= self.next_exposure:
            self.next_exposure += self.sample_period * self.scene.workcell.substeps
            self._expose(self.viewpoint, detect=False, shift=self.view_offset)

    def read_tactile_history(self, side="right", after_ns=0):
        if side not in self.pad_history or type(after_ns) is not int or after_ns < 0:
            raise ValueError("Expected right/left and a non-negative timestamp")
        history = self.pad_history[side]
        return {"ok": True, "side": side, "rate_hz": self.scene.rate,
                "digits": ["thumb", "index", "middle", "ring", "little"],
                "samples": [sample for sample in history if sample["sample_ns"] > after_ns]}

    def _expose(self, viewpoint, *, detect, shift=None):
        if viewpoint != "front" or shift not in (0, None):
            raise ValueError("Only the fixed front RGB-D camera is available")
        shift = 0.0
        if self.sensor == "warp" and not detect:
            rgb, detections = self.camera.render(shift), []
        else:
            rgb, detections = self.camera.capture(shift)
        self.viewpoint = viewpoint
        self.view_offset = shift
        depth, mat, focal = self.camera.depth_frame
        if depth.shape != rgb.shape[:2] or not np.any(np.isfinite(depth) & (depth > 0)):
            raise ValueError("No aligned metric camera depth")
        self.frame = rgb.copy()
        depth = depth.copy()
        self.frame_sequence += 1
        info = {"frame_id": self.frame_sequence, "viewpoint": viewpoint, "view_offset_m": shift,
                "sample_ns": self.scene.clock.monotonic_ns(), "physics_step": self.scene.steps,
                "calibration": calibration(depth, mat, focal),
                "robot": {side: self.read_robot_sensors(side) for side in ("right", "left")}}
        self.frames[self.frame_sequence] = (info, self.frame, depth)
        # Keep a full 20 s picking episode at the default sampling rate plus manual views.
        if len(self.frames) > 128:
            oldest = next(k for k in self.frames if k != getattr(self, "reference_frame", None))
            del self.frames[oldest]
        return info, detections

    def capture_rgbd(self, viewpoint="front", question=None):
        """Take an exposure at the current state. The host handles optional visual questions."""
        info, detections = self._expose(viewpoint, detect=True)
        if getattr(self, "fixed_camera", False) and self.reference_frame is None:
            self.reference_frame = info["frame_id"]
        result = {"ok": True, **info, "visible_fruit": [
            {"center_world_m": d["center"], "estimated_diameter_mm": 2000 * d["radius"]}
            for d in detections]}
        if question:
            result["vision_status"] = "no_live_model_bound"
        return result

    def camera_history(self, after_frame=0):
        if type(after_frame) is not int or after_frame < 0:
            raise ValueError("after_frame must be a non-negative frame number")
        return {"ok": True, "frames": [
            {k: info[k] for k in ("frame_id", "viewpoint", "sample_ns", "physics_step")}
            for key, (info, _, _) in self.frames.items() if key > after_frame]}

    def _lookup_frame(self, frame_id):
        if type(frame_id) is not int or frame_id not in self.frames:
            raise ValueError("Unknown or expired frame_id. Capture a fresh RGB-D pair.")
        return self.frames[frame_id]

    def read_rgbd_region(self, frame_id, x=0, y=0, width=None, height=None, stride=1):
        info, rgb, depth = self._lookup_frame(frame_id)
        h, w = depth.shape
        if not all(type(i) is int for i in (x, y, stride)) or stride < 1:
            raise ValueError("Pixel coordinates and stride must be integers, stride >= 1")
        width = w - x if width is None else width
        height = h - y if height is None else height
        if (type(width) is not int or type(height) is not int
                or not (0 <= x < x + width <= w and 0 <= y < y + height <= h)):
            raise ValueError("Region outside calibrated image")
        region = np.s_[y:y+height:stride, x:x+width:stride]
        z = depth[region]
        return {"ok": True, **info, "origin_xy": [x, y], "stride": stride,
                "rgb": rgb[region].tolist(),
                "depth_m": np.where(np.isfinite(z) & (z > 0), z, None).tolist()}

    def pixel_to_world(self, frame_id, u, v):
        info, rgb, depth = self._lookup_frame(frame_id)
        h, w = depth.shape
        if type(u) is not int or type(v) is not int or not (0 <= u < w and 0 <= v < h):
            raise ValueError("Pixel outside calibrated image")
        z = float(depth[v, u])
        value = {"frame_id": frame_id, "sample_ns": info["sample_ns"], "pixel": [u,v], "rgb": rgb[v,u].tolist()}
        if not math.isfinite(z) or z <= 0:
            return {**value, "ok": False, "detail_code": "depth_unavailable", "depth_m": None}
        k = info["calibration"]
        point = [(u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z]
        world = np.asarray(k["world_from_optical"]) @ [*point, 1.]
        return {**value, "ok": True, "depth_m": z, "camera_xyz_m": point, "world_xyz_m": world[:3].tolist()}

    def world_to_pixel(self, frame_id, world_xyz_m):
        info, _, _ = self._lookup_frame(frame_id)
        k = info["calibration"]
        p = np.asarray(world_xyz_m, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("Expected a finite world point in metres")
        x, y, z, _ = np.linalg.solve(k["world_from_optical"], [*p, 1.])
        if z <= 0:
            return {"ok": False, "detail_code": "behind_camera"}
        u, v = float(k["fx"] * x / z + k["cx"]), float(k["fy"] * y / z + k["cy"])
        return {"ok": True, "frame_id": frame_id, "pixel_uv": [u,v], "depth_m": float(z),
                "in_frame": -.5 <= u < k["width"]-.5 and -.5 <= v < k["height"]-.5}

    def export_observations(self, frame_id=None):
        if frame_id is None and (not self.frames or self.frames[self.frame_sequence][0]["physics_step"] != self.scene.steps):
            self._expose(self.viewpoint, detect=False, shift=self.view_offset)
        frames = self.frames.values() if frame_id is None else [self._lookup_frame(frame_id)]
        rows = []
        history = {side: deque(samples) for side, samples in self.pad_history.items()}
        for info, rgb, z in frames:
            if frame_id is None:
                interval = {"left": [], "right": []}
                for side, samples in history.items():
                    while samples and samples[0]["sample_ns"] <= info["sample_ns"]:
                        interval[side].append(samples.popleft())
                info = {**info, "tactile_since_previous": interval}
            depth = np.where(np.isfinite(z) & (z > 0), np.minimum(z * 1000, 65535), 0)
            rows.append({"state": info, "rgb": base64.b64encode(png(rgb)).decode("ascii"),
                         "depth_mm": base64.b64encode(png(np.rint(depth).astype(np.uint16))).decode("ascii")})
        return rows
