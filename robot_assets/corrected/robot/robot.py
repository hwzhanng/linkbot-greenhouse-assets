"""Spawn and command one rebuilt LKLS73 + L20_8 using Isaac Lab native tensor views."""

import json
import os
from pathlib import Path
import torch
from pxr import UsdGeom, Gf

HERE = Path(__file__).resolve().parent
PARAMETERS = json.loads((HERE / "parameters.json").read_text())
ACTIVE = tuple(k for k, v in PARAMETERS["joints"].items() if v["mimic"] is None)


def spawn(stage, path="/World/Robot", position=(0.0, 0.0, 0.0), yaw_degrees=0.0):
    gpu = os.environ.get("LINKBOT_PHYSICS_DEVICE", "cpu").startswith("cuda")
    file_name = "LinkBot_GPU.usdc" if gpu else "LinkBot_Tomato.usdc"
    root = UsdGeom.Xform.Define(stage, path)
    root.GetPrim().GetReferences().AddReference(
        str(
            Path(
                os.environ.get("LINKBOT_ASSET", HERE / file_name)
            ).resolve()
        )
    )
    root.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    root.AddRotateZOp().Set(float(yaw_degrees))
    return root


class Robot:
    def __init__(self, sim, path="/World/Robot"):
        self.sim, self.path = sim, path
        self._physics_view = None
        if self.view.count != 1:
            raise ValueError("Expected one mounted articulation")
        self.names = list(self.view.shared_metatype.dof_names)
        self.active = tuple(ACTIVE)
        self.slots = [self.names.index(n) for n in self.active]
        self.device = self.view.get_dof_positions().device
        self.index = torch.tensor([0], dtype=torch.int32, device=self.device)
        j = PARAMETERS["joints"]
        self.lower = torch.tensor(
            [j[n]["lower_rad"] for n in self.active], device=self.device
        )
        self.upper = torch.tensor(
            [j[n]["upper_rad"] for n in self.active], device=self.device
        )
        self.home = torch.tensor(
            [j[n]["home_rad"] for n in self.active], device=self.device
        )

    @property
    def view(self):
        phys = self.sim.physics_sim_view
        if phys is not self._physics_view:
            self._view = phys.create_articulation_view(self.path)
            self._physics_view = phys
        return self._view

    def command(self, angle_rad):
        q = torch.as_tensor(angle_rad, dtype=torch.float32, device=self.device)
        if q.shape != (46,) or not torch.isfinite(q).all():
            raise ValueError("Expected 46 finite joint angles in rad")
        command = torch.zeros((1, len(self.names)), device=self.device)
        command[0, self.slots] = q.clamp(self.lower, self.upper)
        self.view.set_dof_position_targets(command, self.index)

    def reset(self):
        q = torch.tensor(
            [
                [
                    PARAMETERS["joints"].get(n, {}).get("home_rad", 0.0)
                    for n in self.names
                ]
            ],
            device=self.device,
        )
        self.view.set_dof_positions(q, self.index)
        self.view.set_dof_velocities(torch.zeros_like(q), self.index)
        self.command(self.home)
