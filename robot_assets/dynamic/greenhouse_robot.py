"""Load selected whole plants or the full greenhouse before resetting Isaac Lab."""

import json
import os
import sys
from pathlib import Path
from pxr import Usd, UsdPhysics, Sdf


def crop_directory():
    local = Path(__file__).resolve().parents[2] / "physics"
    default = (
        local
        if (local / "scenes/greenhouse_hand.usda").is_file()
        else Path("/home/descfly/linkagent/physics")
    )
    return Path(os.environ.get("LINKBOT_CROP", default)).resolve()


def load_greenhouse(stage, plants=None):
    """Include each selected whole plant, greenhouse structures and station surfaces."""
    crop = crop_directory()
    if str(crop) not in sys.path:
        sys.path.insert(0, str(crop))
    from hand_greenhouse import add_greenhouse

    if plants is None:
        return add_greenhouse(stage)
    selected = {plants} if isinstance(plants, str) else set(plants)
    records = json.loads((crop / "build/canopy_organs.json").read_text())
    existing = {r["plant"] for r in records.values()}
    if not selected or not selected.issubset(existing):
        raise ValueError(f"Invalid plant selection {sorted(selected - existing)}")
    src = Usd.Stage.Open(str(crop / "scenes/greenhouse.usda"))
    base = "/World/Crop"
    keep = {
        "/World/Robot",
        "/World/HandContact",
        base + "/HandMaterials",
        "/Render",
        "/OmniverseKit",
    }
    keep.update(str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    for name in selected:
        token = "_" + name.replace("-", "_") + "_"
        for p in src.GetPrimAtPath("/Greenhouse/Context").GetChildren():
            n = p.GetName()
            prefix = base + "/Context/" + n
            if n == "Joints":
                keep.update(
                    prefix + "/" + z.GetName()
                    for z in p.GetChildren()
                    if token in z.GetName()
                )
            elif n in {
                "Sim" + t for t in ("Fruit", "Pedicel", "Truss", "Branch", "Leaf")
            }:
                keep.update(
                    prefix + "/" + k
                    for k, r in records.items()
                    if r["plant"] == name and n == "Sim" + r["kind"]
                )
            else:
                keep.add(prefix)
    keep.update(
        base + "/SoftFruit/" + k
        for k, r in records.items()
        if r["plant"] in selected and r["kind"] == "Fruit"
    )
    stage.SetPopulationMask(
        Usd.StagePopulationMask([Sdf.Path(p) for p in sorted(keep)])
    )
    return add_greenhouse(stage)


def plant_check(sim, b):
    import numpy as np
    from robot import Robot, spawn

    load_greenhouse(sim.stage, b.args.plant)
    from hand_greenhouse import CanopyInteraction

    records = json.loads((crop_directory() / "build/canopy_organs.json").read_text())
    bodies = {
        k: r
        for k, r in records.items()
        if r["plant"] == b.args.plant and r["kind"] == "Fruit"
    }
    center = np.mean([r["center"] for r in bodies.values()], axis=0)
    spawn(sim.stage, position=(center[0] + 0.95, center[1], 1.245))
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    canopy = CanopyInteraction(sim)
    assert set(canopy.fracture.keys) == set(bodies)
    for _ in range(32):
        robot.command(robot.home)
        canopy.step()
    xs = robot.view.get_dof_positions()
    assert np.isfinite(xs.cpu().numpy()).all()
    b.dump(
        "plant_" + b.args.plant,
        dict(
            plant=b.args.plant,
            steps=32,
            hz=b.args.hz,
            fruit_count=len(bodies),
            native_fruit_ids=sorted(canopy.fracture.keys),
            active_commands=len(robot.active),
            all_joint_positions_finite=True,
            fractures=len(canopy.fracture.failure),
        ),
    )
    canopy.close()
