"""Free drop of two excised on-vine fruits with their original mass, skin and material history."""

from pathlib import Path
import json
import os
import sys
import traceback
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    from pxr import PhysicsSchemaTools, PhysxSchema
    from omni.physx import get_physx_simulation_interface
    from harvest_context import HarvestContext, harvest_config
    from pinch import tissue
    from fruit_history import FruitHistory
    from workshop_floor import add_workshop_floor

    sim = HarvestContext(harvest_config())
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    add_workshop_floor(stage)
    records = json.loads((HERE / "physics/build/canopy_organs.json").read_text())
    folder = next((HERE / "physics/scenes").glob("hand_contact_*/R02-P03.usdc")).parent
    specimens = [
        ("F_R02_P03_T02_02", "Packing_slab", (-1.52, -8.85, 1.0)),
        ("F_R02_P03_T02_04", "Soil_surface", (-1.52, -6.0, 1.0)),
    ]
    keys = {}
    for i, (key, _, xyz) in enumerate(specimens):
        root = f"/World/Test/B{i}"
        tissue(
            stage, root, records[key], key, folder, np.asarray(xyz), fixed_core=False
        )
        keys[root + "/Core"] = key
        for body in stage.GetPrimAtPath(root + "/Tissue").GetChildren():
            if body.GetName().startswith("Patch"):
                PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
    sim.reset()
    cores = sim.physics_sim_view.create_rigid_body_view("/World/Test/*/Core")
    history = FruitHistory(sim, "/World/Test", cores, records, fixture_keys=keys)
    owners = {
        PhysicsSchemaTools.sdfPathToInt(path): keys[
            cores.prim_paths[int(history.owner[i])]
        ]
        for i, path in enumerate(history.patches.prim_paths)
    }
    hits = {}

    def contact(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            for body, other in ((h.actor0, h.collider1), (h.actor1, h.collider0)):
                if body in owners:
                    path = str(PhysicsSchemaTools.intToSdfPath(other))
                    if path.startswith("/World/WorkshopFloor/"):
                        hits.setdefault(owners[body], (step / 960, path))

    _subscription = get_physx_simulation_interface().subscribe_contact_report_events(
        contact
    )
    track = []
    for step in range(4 * 960):
        history.step(1 / 960)
        sim.step(render=False)
        track.append(cores.get_transforms()[:, :3].numpy().copy())
    trace = np.array(track)
    out = {}
    for j, path in enumerate(cores.prim_paths):
        key = keys[path]
        expect = next(surface for k, surface, _ in specimens if k == key)
        when, land = hits[key]
        z = trace[-240:, j, 2]
        out[key] = dict(
            surface=land,
            first_contact_s=when,
            final_z_m=float(z[-1]),
            final_quarter_second_z_range_m=float(z.max() - z.min()),
        )
        assert (
            expect in land
            and 0.38 < when < 0.49
            and 0.008 < z.min() < 0.12
            and np.ptp(z) < 0.008
        ), out
    dest = Path(os.environ["LINKBOT_RESULTS"])
    np.savez_compressed(
        dest / "drop_fruit.npz",
        xyz=trace,
        keys=[keys[p] for p in cores.prim_paths],
        hz=960,
    )
    (dest / "drop_fruit.json").write_text(json.dumps(out, indent=2) + "\n")


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
