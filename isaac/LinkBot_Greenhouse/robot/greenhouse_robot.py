"""Load selected whole plants or the full greenhouse before resetting Isaac Lab."""

import json
import os
import sys
from pathlib import Path
from functools import lru_cache
from pxr import Usd, UsdPhysics, Sdf


def crop_directory():
    local = Path(__file__).resolve().parents[1] / "physics"
    return Path(os.environ.get("LINKBOT_CROP", local)).resolve()


@lru_cache(maxsize=2)
def _scope_catalog(scene_path, stamps):
    # Keep only immutable path names. A reset must always create new PhysX/Stage objects.
    src = Usd.Stage.Open(str(scene_path))
    context = src.GetPrimAtPath("/Greenhouse/Context")
    return (tuple(p.GetName() for p in context.GetChildren()),
            tuple(p.GetName() for p in context.GetChild("Joints").GetChildren()))


def scope_catalog(crop):
    scenes = crop / "scenes"
    paths = (scenes / "greenhouse.usda", scenes / "canopy_physics.usdc", scenes / "greenhouse_botanical.usdc")
    return _scope_catalog(paths[0], tuple((p.stat().st_size,p.stat().st_mtime_ns) for p in paths))


def load_greenhouse(stage, plants=None, *, sector_tissue=True):
    """Include each selected whole plant, greenhouse structures and station surfaces."""
    crop = crop_directory()
    if str(crop) not in sys.path:
        sys.path.insert(0, str(crop))
    from hand_greenhouse import add_greenhouse, read_asset_json

    if plants is None:
        return add_greenhouse(stage)
    selected = {plants} if isinstance(plants, str) else set(plants)
    records = read_asset_json(crop / "build/canopy_organs.json")
    existing = {r["plant"] for r in records.values()}
    if not selected or not selected.issubset(existing):
        raise ValueError(f"Invalid plant selection {sorted(selected - existing)}")
    children, joint_names = scope_catalog(crop)
    base = "/World/Crop"
    keep = {
        "/World/Robot",
        "/World/HandContact",
        base + "/HandMaterials",
        base + "/Context/SubstrateMaterials",
        "/Render",
        "/OmniverseKit",
    }
    keep.update(str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    for name in selected:
        token = "_" + name.replace("-", "_") + "_"
        for n in children:
            prefix = base + "/Context/" + n
            if n == "Joints":
                keep.update(
                    prefix + "/" + joint for joint in joint_names if token in joint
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
        base + "/SoftFruit/" + k + ("" if sector_tissue else "/Surface")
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
