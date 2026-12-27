"""One PhysX configuration and one synchronous episode reset for the harvesting workcell."""

import os

from isaaclab.sim import SimulationCfg, SimulationContext


def harvest_config(hz=960, **kwargs):
    cfg = SimulationCfg(
        dt=1 / hz, device=os.environ.get("LINKBOT_PHYSICS_DEVICE", "cpu"), enable_scene_query_support=True, **kwargs
    )
    cfg.physx.friction_offset_threshold = 0.001
    cfg.physx.friction_correlation_distance = 0.001
    cfg.physx.enable_external_forces_every_iteration = True
    cfg.physx.max_velocity_iteration_count = 0
    cfg.physx.enable_ccd = True
    cfg.physx.bounce_threshold_velocity = 0.10
    return cfg


class HarvestContext(SimulationContext):
    """Restore fruit constraints and filters before PhysX rebuilds its contact caches."""

    def reset(self, soft=False):
        # Full contact callbacks include both actor IDs and tangential impulses. Direct
        # GPU mode suppresses those callbacks in Kit 107.3, even when bodies collide.
        if self.cfg.device.startswith("cuda"):
            self.carb_settings.set_bool("/physics/suppressReadback", False)
        crops = list(getattr(self, "crop_interactions", ()))
        for crop in crops:
            crop._prepare_reset()
        super().reset(soft=False if crops else soft)
        for crop in crops:
            crop._bind()
