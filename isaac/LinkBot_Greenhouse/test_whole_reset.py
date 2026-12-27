"""Trigger the production fracture logic once per plant, and restore the whole native canopy twice."""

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
    from harvest_context import HarvestContext, harvest_config
    from greenhouse_robot import load_greenhouse
    from hand_greenhouse import CanopyInteraction
    from pxr import UsdPhysics

    sim = HarvestContext(harvest_config())
    load_greenhouse(sim.stage)
    sim.reset()
    crop = CanopyInteraction(sim)
    records = json.loads((HERE / "physics/build/canopy_organs.json").read_text())

    def capture():
        return [
            (
                list(view.prim_paths),
                view.get_transforms().clone(),
                view.get_velocities().clone(),
            )
            for view in [
                *crop.recontact.banks,
                crop.history.patches,
                crop.station_history.cores,
                crop.station_history.patches,
            ]
        ]

    rest = capture()
    mass = crop.flexure.inertia.copy()
    selected = {}
    for i, key in enumerate(crop.fracture.keys):
        selected.setdefault(records[key]["plant"], (i, key))
    assert len(selected) == 132 and len(crop.fracture.keys) == 2992
    trials = []
    for _ in range(2):
        indices = torch.tensor([i for i, key in selected.values()])
        crop.fracture.threshold[indices] = -1
        crop.step()
        actual = int((~crop.fracture.active).sum())
        assert actual == len(selected)
        # Exercise the same creep and compressive-set state update used by physical loading.
        for history in (crop.history, crop.station_history):
            history.response(history.radius * 0.16, 0.10)
            assert history.set_m.any() and history.delay.any()
        sim.reset()
        assert (
            not crop.station_history.set_m.any()
            and not crop.station_history.delay.any()
        )
        assert (
            crop.fracture.active.all() and not crop.broken and not crop.fracture.failure
        )
        assert (
            not crop.history.set_m.any()
            and not crop.history.delay.any()
            and not crop.recontact.armed.any()
        )
        assert all(
            UsdPhysics.Joint.Get(sim.stage, "/World/Crop/Context/Joints/AZ_" + key[2:])
            .GetJointEnabledAttr()
            .Get()
            for _, key in selected.values()
        )
        np.testing.assert_allclose(crop.flexure.inertia, mass, rtol=0, atol=1e-11)
        current = capture()
        error = []
        for (a, p, v), (b, x, y) in zip(rest, current):
            assert a == b
            error.append((float((p - x).abs().max()), float((v - y).abs().max())))
        assert np.max(error) < 2e-5
        trials.append(
            dict(
                triggered=actual,
                station_fruits=crop.station_history.cores.count,
                station_sectors=crop.station_history.patches.count,
                checked_canopy_bodies=sum(len(paths) for paths, _, _ in rest[:-2]),
                active_after_reset=int(crop.fracture.active.sum()),
                checked_native_bodies=sum(len(paths) for paths, _, _ in rest),
                max_pose_error=max(x for x, y in error),
                max_velocity_error=max(y for x, y in error),
            )
        )
    crop.close()
    (Path(os.environ["LINKBOT_RESULTS"]) / "whole_reset.json").write_text(
        json.dumps(trials, indent=2) + "\n"
    )


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
