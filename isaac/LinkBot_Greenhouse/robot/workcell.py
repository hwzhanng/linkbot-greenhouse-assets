"""Fixed-step harvesting workcell for Isaac Lab callers using the 46 active joint targets."""

from fractions import Fraction
from harvest_context import harvest_config, HarvestContext
from greenhouse_robot import load_greenhouse
from hand_greenhouse import CanopyInteraction
from robot import Robot, spawn


class HarvestWorkcell:
    def __init__(self, plant, position, yaw_degrees=0.0, control_hz=30):
        count = Fraction(960, 1) / Fraction(str(control_hz))
        if count.denominator != 1 or count <= 0:
            raise ValueError("Control frequency must divide the 960 Hz physics rate")
        self.substeps = int(count)
        self.sim = HarvestContext(harvest_config(960))
        self.sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
        load_greenhouse(self.sim.stage, plant)
        spawn(self.sim.stage, position=position, yaw_degrees=yaw_degrees)
        self.sim.reset()
        self.robot = Robot(self.sim)
        self.robot.reset()
        self.canopy = CanopyInteraction(self.sim)

    def step(self, targets):
        self.robot.command(targets)
        for _ in range(self.substeps):
            self.canopy.step()
        return self.observation()

    def observation(self):
        return {
            "joints": self.robot.view.get_dof_positions().clone(),
            "fruit_poses": self.canopy.fracture.fruit.get_transforms().clone(),
            "attached": self.canopy.fracture.active.clone(),
        }

    def reset(self):
        self.sim.reset()
        self.robot.reset()
        return self.observation()

    def close(self):
        self.canopy.close()
