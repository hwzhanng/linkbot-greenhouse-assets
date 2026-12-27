"""One PhysX configuration and one synchronous episode reset for the harvesting workcell."""

from isaaclab.sim import SimulationCfg, SimulationContext


def harvest_config(hz=960, **kwargs):
    cfg = SimulationCfg(
        dt=1 / hz, device="cpu", enable_scene_query_support=True, **kwargs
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
        crops = list(getattr(self, "crop_interactions", ()))
        for crop in crops:
            crop._prepare_reset()
        super().reset(soft=False if crops else soft)
        for crop in crops:
            crop._bind()
