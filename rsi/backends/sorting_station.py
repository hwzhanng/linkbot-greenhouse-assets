"""Sorting station with registered RGB-D and the shared motor API."""

import json
import os

from backends.linkbot_survey import LinkBotSurvey
from backends.sorting_cell import Inventory
from module.robotics.factory import build_robotics_bundle
from module.rsi.benchmark.orders import HZ, SURFACES, setup
from proto import ArmSide


class SortingStation(LinkBotSurvey):
    # The table exposes registered pixels and robot sensing. There is no
    # plant detection service behind the inherited compatibility names.
    unavailable_services = dict.fromkeys(
        ("scan_zone", "inspect_cluster", "select_harvest_target", "target_reobserve",
         "check_reachability", "pregrasp_clearance_check", "move_to_pick_ready"),
        "No detection service on this camera. Use capture_rgbd and read_rgbd_region.",
    )

    def public_primitives(self):
        tools = super().public_primitives()
        def unavailable(name):
            def reply(*args, **kwargs):
                return dict(ok=False, detail_code="service_unavailable", service=name,
                            message=self.unavailable_services[name])
            return reply
        tools.update({name: unavailable(name) for name in self.unavailable_services})
        return tools

    def commission(self, order, *, hz=240):
        from backends.linkbot_cuda_camera import CudaCamera

        class TableCamera(CudaCamera):
            render_device = "cuda:0"

            def capture(self, shift):
                return self.render(shift), []

        self.fixed_camera = True
        self.bay = 0
        self.plant = "TS-01"
        self.station = dict(
            **setup(order), kind="sorting", order=order, hz=hz, physics_variant="ts01"
        )
        self.scene = build_robotics_bundle(
            dict(
                type="isaac_greenhouse",
                asset_root=str(self.root),
                plant=self.plant,
                station=self.station,
                use_g20=True,
                control_hz=HZ,
                tolerance_rad=0.025,
            ),
            side=ArmSide.RIGHT,
        )
        self.scene.ports_for("left")
        for _ in range(HZ):
            self.scene.step()
        self.camera = TableCamera(self.scene, 0.0, self.station["site"], self.plant, self.station)
        self.grasp_geometry = json.loads((self.root / "results/field/960/motion.json").read_text())
        self.start_observations(float(os.environ.get("LINKBOT_CAMERA_HZ", "4")))
        self.scene.pick_observer = Inventory(self.scene, order)
        self.start_elbow = self.arm_state()["joint_positions_rad"][3]
        self.parking_error = None
        return dict(
            station=self.plant, camera=self.sensor, backend="isaac_lab", **self.scene.physics_info
        )

    def get_task_context(self):
        return dict(
            target_zones=[self.plant],
            unavailable_services=self.unavailable_services,
            surfaces=SURFACES,
            sensors=dict(
                hand_mapping=self.scene.g20.mapping_id,
                hand_logical_indices=[c.logical_index for c in self.scene.g20.channels],
                camera=["front"],
                arms=["left", "right"],
                hand="G20",
                sdk_hz=HZ,
                arm_trajectory_hz=1 / self.scene.trajectory_period,
                resolution_xy=[640, 512],
                camera_history_hz=HZ / self.sample_period,
            ),
            hand_calibration=dict(
                reference_contact_center_palm_m=self.grasp_geometry["contact_center_palm"],
                thumb_normal_palm=self.grasp_geometry["thumb_normal_palm"],
            ),
        )

    def evaluate_oracle(self):
        return self.scene.pick_observer.report()
