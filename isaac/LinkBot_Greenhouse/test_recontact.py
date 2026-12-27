"""Separate, rearm and recontact one fruit pair and one leaf pair in an actual plant."""

import json
import os
import sys
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from pxr import PhysicsSchemaTools, Sdf, PhysxSchema
    from omni.physx import get_physx_simulation_interface
    from harvest_context import HarvestContext, harvest_config
    from greenhouse_robot import load_greenhouse
    from hand_greenhouse import CanopyInteraction

    sim = HarvestContext(harvest_config())
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    load_greenhouse(sim.stage, "R02-P03")
    for kind, group in (("Leaf", "SimLeaf"), ("Fruit", "SimFruit")):
        for body in sim.stage.GetPrimAtPath(
            "/World/Crop/Context/" + group
        ).GetChildren():
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
    sim.reset()
    canopy = CanopyInteraction(sim)
    report = {}
    for kind in ("Leaf", "Fruit"):
        sim.reset()
        rc = canopy.recontact
        prefix = kind[0] + "_"
        i = next(
            i
            for i, (a, b) in enumerate(rc.pairs)
            if rc.names[a].startswith(prefix) and rc.names[b].startswith(prefix)
        )
        a, b = rc.pairs[i]
        assert not rc.armed[i]
        a_ids, b_ids = [
            {
                PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
                for path in rc.paths[owner]
            }
            for owner in (a, b)
        ]
        impulses = []

        def contacts(headers, data):
            for h in headers:
                if not (
                    (h.actor0 in a_ids and h.actor1 in b_ids)
                    or (h.actor1 in a_ids and h.actor0 in b_ids)
                ):
                    continue
                for hit in data[
                    h.contact_data_offset : h.contact_data_offset + h.num_contact_data
                ]:
                    impulses.append(float(np.linalg.norm(hit.impulse)))

        _subscription = (
            get_physx_simulation_interface().subscribe_contact_report_events(contacts)
        )
        banks = [*rc.banks, canopy.history.patches]
        movers = []
        for v in banks:
            indices = [
                idx for idx, path in enumerate(v.prim_paths) if path in rc.paths[a]
            ]
            if indices:
                movers.append(
                    (
                        v,
                        torch.tensor(indices, dtype=torch.int32),
                        v.get_transforms().clone(),
                    )
                )

        def place(shift):
            for v, ids, initial in movers:
                tr = initial.clone()
                tr[ids, :3] += torch.tensor(shift, dtype=tr.dtype)
                v.set_transforms(tr, ids)
                v.set_velocities(torch.zeros_like(v.get_velocities()), ids)

        def closest_proxy_alignment():
            ca = rc.offset[rc.boxes[a]] + rc.initial[a]
            cb = rc.offset[rc.boxes[b]] + rc.initial[b]
            dist = np.linalg.norm(ca[:, None] - cb, axis=2)
            ia, ib = np.unravel_index(dist.argmin(), dist.shape)
            return cb[ib] - ca[ia]

        shift = closest_proxy_alignment()
        # Prescribe the same geometry before and after the production filter transition.
        place(shift)
        sim.step(render=False)
        blocked = sum(impulses)
        assert blocked == 0
        place([0, 0, 0.8])
        rc.update()
        assert rc.armed[i]
        impulses.clear()
        for fraction in (0.25, 0.5, 0.75, 1.0):
            place(fraction * shift)
            sim.step(render=False)
        restored = sum(impulses)
        assert restored > 1e-7, (kind, rc.names[a], rc.names[b], shift, restored)
        report[kind] = dict(
            pair=[rc.names[a], rc.names[b]],
            filtered_impulse_Ns=blocked,
            recontact_impulse_Ns=restored,
            native_points=len(impulses),
        )
        _subscription = None
    canopy.close()
    (Path(os.environ["LINKBOT_RESULTS"]) / "recontact.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
