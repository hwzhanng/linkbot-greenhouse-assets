"""Run one commanded motion using only the files shipped in the portable distribution."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
import traceback
from isaaclab.app import AppLauncher

pa = argparse.ArgumentParser()
pa.add_argument("--from-package", type=Path)
pa.add_argument("--out", type=Path, required=True)
AppLauncher.add_app_launcher_args(pa)
pa.set_defaults(headless=True, device="cpu")
args = pa.parse_args()
app = AppLauncher(args).app


def check(work):
    from pxr import UsdGeom, UsdPhysics
    from isaacsim.core.utils.stage import open_stage
    from isaaclab.sim import SimulationCfg, SimulationContext
    from zipfile import ZipFile
    import torch

    os.environ.pop("LINKBOT_ASSET", None)
    local = Path(__file__).resolve().parent
    expected = {}
    for name in (
        "LinkBot_Tomato.usdc",
        "standalone.usda",
        "robot.py",
        "parameters.json",
    ):
        target = work / name
        if args.from_package:
            with ZipFile(args.from_package) as arc:
                target.write_bytes(arc.read("robot_assets/dynamic/" + name))
        else:
            shutil.copyfile(local / name, target)
        expected[name] = hashlib.sha256(target.read_bytes()).hexdigest()
    sys.path.insert(0, str(work))
    from robot import Robot

    assert Path(sys.modules["robot"].__file__).parent == work
    if not open_stage(str(work / "standalone.usda")):
        raise RuntimeError("Could not open extracted stage")
    cfg = SimulationCfg(dt=1 / 960, device="cpu", physics_prim_path="/World/Physics")
    cfg.physx.enable_external_forces_every_iteration = True
    cfg.physx.friction_offset_threshold = 0.001
    cfg.physx.friction_correlation_distance = 0.001
    sim = SimulationContext(cfg)
    stage = sim.stage
    layers = [Path(l.realPath).resolve() for l in stage.GetUsedLayers() if l.realPath]
    assert set(layers) == {work / "LinkBot_Tomato.usdc", work / "standalone.usda"}, (
        layers
    )
    assert (
        UsdGeom.GetStageUpAxis(stage) == "Z"
        and UsdGeom.GetStageMetersPerUnit(stage) == 1.0
    )
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    col = robot.names.index("R4_Joint")
    start = robot.view.get_dof_positions()[0, col].item()
    q = robot.home.clone()
    q[robot.active.index("R4_Joint")] += 0.10
    robot.command(q)
    for _ in range(256):
        sim.step(render=False)
    end = robot.view.get_dof_positions()[0, col].item()
    mass = robot.view.get_masses()
    assert torch.isfinite(mass).all() and mass.min() > 0 and end > start + 0.01
    return dict(
        opened_local_stage=True,
        shipped_sha256=expected,
        dependencies=[p.name for p in sorted(layers)],
        mass_unit=UsdPhysics.GetStageKilogramsPerUnit(stage),
        metre_unit=UsdGeom.GetStageMetersPerUnit(stage),
        up_axis=str(UsdGeom.GetStageUpAxis(stage)),
        step_dt_s=sim.get_physics_dt(),
        steps=256,
        bodies=mass.shape[1],
        dofs=len(robot.names),
        total_native_mass_kg=float(mass.double().sum()),
        command_count=len(robot.active),
        joint="R4_Joint",
        initial_rad=start,
        command_delta_rad=0.1,
        achieved_delta_rad=end - start,
    )


try:
    with tempfile.TemporaryDirectory(prefix="linkbot-standalone-") as temp:
        report = check(Path(temp))
    args.out.write_text(json.dumps(report, indent=2) + "\n")
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
