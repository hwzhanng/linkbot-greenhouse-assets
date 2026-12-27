"""A delayed radial branch and compressive set on the individual native fruit sectors."""

import torch
import numpy as np
from pxr import UsdPhysics as P
from canopy_fracture import rotate

from fruit_contact import HOLD, TISSUE


class FruitHistory:
    def __init__(
        self,
        sim,
        root,
        cores,
        records,
        *,
        fixture_keys=None,
        fixture_patch_pattern=None,
    ):
        self.cores = cores
        self.patches = sim.physics_sim_view.create_rigid_body_view(
            fixture_patch_pattern
            or root + ("/*/Tissue/Patch*" if fixture_keys else "/SoftFruit/F_*/Patch*")
        )
        names = {p: i for i, p in enumerate(cores.prim_paths)}
        ids = []
        reference = []
        axes = []
        spring = []
        stages = []
        radii = []
        from soft_fruit import DIRECTIONS

        for path in self.patches.prim_paths:
            parent, sector = path.rsplit("/", 1)
            key = parent.rsplit("/", 1)[1]
            i = int(sector[5:])
            j = P.Joint.Get(sim.stage, parent + f"/Spring{i:02d}")
            corepath = str(j.GetBody0Rel().GetTargets()[0])
            ids.append(names[corepath])
            if fixture_keys:
                key = fixture_keys[corepath]
            reference.append(list(j.GetLocalPos0Attr().Get()))
            axes.append(DIRECTIONS[i])
            radii.append(
                abs(j.GetPrim().GetAttribute("limit:transX:physics:low").Get()) / 0.15
            )
            spring.append(P.DriveAPI(j.GetPrim(), "transX").GetStiffnessAttr().Get())
            stages.append(TISSUE[records[key]["maturity"]])

        self.view_device = cores.get_transforms().device
        compute_device = torch.device(sim.cfg.device)
        def tensor(x):
            return torch.as_tensor(
                np.asarray(x), dtype=torch.float32, device=compute_device
            )

        self.owner = torch.tensor(
            ids, dtype=torch.long, device=compute_device
        )
        self.offset = tensor(reference)
        self.axis = tensor(axes)
        self.k = tensor(spring)
        self.radius = tensor(radii)
        self.fraction, self.tau, self.yield_strain = tensor(stages).T
        self.delay = torch.zeros_like(self.k)
        self.set_m = torch.zeros_like(self.k)
        self.com = cores.get_coms()[:, :3].to(self.k.device).clone()
        self.core_ids = torch.arange(
            len(names), dtype=torch.int32, device=self.view_device
        )
        self.patch_ids = torch.arange(len(ids), dtype=torch.int32, device=self.view_device)
        self._decay_dt = None

    def response(self, compression, dt):
        if self._decay_dt != dt:
            self._rate = -torch.expm1(-dt / self.tau)
            self._decay_dt = dt
        # The elastic radial drive already supplies the instantaneous restoring force.
        # Permanent indentation never exceeds 2% of the local radial dimension.
        target = (
            HOLD["plastic_set_gain"]
            * (compression - self.radius * self.yield_strain).clamp_min(0)
        ).minimum(HOLD["max_set_fraction"] * self.radius)
        self.set_m = torch.maximum(self.set_m, target)
        self.delay += self._rate * (compression - self.set_m - self.delay)
        return -self.k * (self.fraction * self.delay + self.set_m)

    def step(self, dt):
        core = self.cores.get_transforms().to(self.k.device)
        pp = self.patches.get_transforms()[:, :3].to(self.k.device)
        q = core[self.owner, 3:]
        axis = rotate(q, self.axis)
        neutral = core[self.owner, :3] + rotate(q, self.offset)
        compression = ((neutral - pp) * axis).sum(1)
        force = self.response(compression, dt)[:, None] * axis
        # Equal and opposite forces at the same world position conserve angular momentum.
        com = core[:, :3] + rotate(core[:, 3:], self.com)
        cf = torch.zeros_like(core[:, :3]).contiguous()
        ct = torch.zeros_like(cf)
        cf.index_add_(0, self.owner, -force)
        ct.index_add_(0, self.owner, torch.linalg.cross(pp - com[self.owner], -force))
        self.patches.apply_forces_and_torques_at_position(
            force.contiguous().to(self.view_device), None, None, self.patch_ids, True
        )
        self.cores.apply_forces_and_torques_at_position(
            cf.to(self.view_device), ct.to(self.view_device), None, self.core_ids, True
        )
