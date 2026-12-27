"""Drop two deformable tomatoes beside the table and measure contact on the original slab and soil."""

import argparse
import json
import os
from pathlib import Path
from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
app = AppLauncher(parser.parse_args()).app

import numpy as np
from harvest_context import HarvestContext, harvest_config
from omni.physx import get_physx_simulation_interface
from pxr import Gf, PhysicsSchemaTools, UsdGeom
from soft_fruit import activate_fruits
from workshop_floor import add_workshop_floor


def run():
    hz = int(os.getenv("HARVEST_DROP_HZ", "960"))
    sim = HarvestContext(harvest_config(hz))
    stage = sim.stage
    base = "/World/Asset"
    UsdGeom.Xform.Define(stage, base).GetPrim().GetReferences().AddReference(
        str(HERE / "scenes/greenhouse.usda")
    )
    stage.GetPrimAtPath(base + "/Context").SetActive(False)
    add_workshop_floor(stage)
    ids = ["TS-F021", "TS-F020"]
    positions = [(-1.52, -8.85, 1.0), (-1.52, -6.0, 1.0)]
    for fid, xyz in zip(ids, positions):
        fruit = stage.GetPrimAtPath(base + "/Station/Fruit/" + fid.replace("-", "_"))
        inverse = UsdGeom.XformCache().GetParentToWorldTransform(fruit).GetInverse()
        fruit.GetAttribute("xformOp:translate").Set(inverse.Transform(Gf.Vec3d(*xyz)))
    active = activate_fruits(stage, base, ids)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    sim.reset()
    fruits = [
        sim.physics_sim_view.create_rigid_body_view(data["rigid_path"])
        for data in active.values()
    ]
    from fruit_history import FruitHistory

    cores = sim.physics_sim_view.create_rigid_body_view(base + "/Station/Fruit/TS_F*")
    members = {data["rigid_path"]: k for k, data in active.items()}
    station_rows = {
        fid.replace("-", "_"): r
        for fid, r in json.loads((HERE / "build/sorting.json").read_text())[
            "bodies"
        ].items()
    }
    history = FruitHistory(
        sim,
        base,
        cores,
        station_rows,
        fixture_keys=members,
        fixture_patch_pattern=base + "/SoftFruit/TS_F*/Patch*",
    )
    actor = {
        PhysicsSchemaTools.sdfPathToInt(path): k
        for k, v in active.items()
        for path in v["paths"]
    }
    hits = {}

    def contact(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            for body, other in ((h.actor0, h.collider1), (h.actor1, h.collider0)):
                if body not in actor:
                    continue
                path = str(PhysicsSchemaTools.intToSdfPath(other))
                if path.startswith("/World/WorkshopFloor/"):
                    key = actor[body]
                    hits.setdefault(key, dict(shape=path, time_s=n / hz))

    _contact_subscription = (
        get_physx_simulation_interface().subscribe_contact_report_events(contact)
    )
    trace = []
    for n in range(4 * hz):
        history.step(1 / hz)
        sim.step(render=False)
        trace.append([v.get_transforms()[0, :3].numpy().copy() for v in fruits])
    trace = np.array(trace)
    entries = []
    for i, k in enumerate(active):
        settled = trace[-round(0.25 * hz) :, i, 2]
        expect = "Packing_slab_1_1" if i == 0 else "Floor___compacted_sandy_loam"
        entries.append(
            dict(
                id=k,
                initial_center_z_m=positions[i][2],
                range_at_two_seconds_m=float(
                    np.ptp(trace[round(1.75 * hz) : 2 * hz, i, 2])
                ),
                final_center_z_m=float(settled[-1]),
                settled_vertical_range_m=float(np.ptp(settled)),
                first_ground_contact=hits.get(k),
                passed=bool(
                    expect in hits.get(k, {}).get("shape", "")
                    and 0.012 < settled.min() < 0.12
                    and np.ptp(settled) < 0.008
                ),
            )
        )
    out = Path(os.environ.get("LINKBOT_RESULTS", HERE.parent / "results")) / "floor"
    out.mkdir(parents=True, exist_ok=True)
    (out / "drop.json").write_text(json.dumps(entries, indent=2))
    np.savez_compressed(out / "drop.npz", xyz=trace, hz=hz, ids=list(active))
    print(entries, flush=True)
    if not all(row["passed"] for row in entries):
        raise RuntimeError("Ground drop validation failed")


try:
    run()
except Exception:
    import traceback, sys

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
