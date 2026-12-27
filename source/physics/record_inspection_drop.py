"""Record the TS-01 inspection drop using the materials and placement of the greenhouse."""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
from isaaclab.sim import SimulationCfg, SimulationContext
from pxr import Gf, UsdGeom


def record():
    hz = 240
    sim = SimulationContext(SimulationCfg(device=args.device, dt=1/hz, gravity=(0, 0, -9.81)))
    asset = UsdGeom.Xform.Define(sim.stage, "/World/Station")
    asset.GetPrim().GetReferences().AddReference(str(root/"scenes/greenhouse.usda"), "/Greenhouse/Station")
    from workshop_floor import add_workshop_floor
    add_workshop_floor(sim.stage)
    path = "/World/Station/Fruit/TS_F021"
    pos = sim.stage.GetPrimAtPath(path).GetAttribute("xformOp:translate")
    pos.Set(pos.Get() + Gf.Vec3d(0, 0, .10))
    sim.reset()
    bodies = sim.physics_sim_view.create_rigid_body_view("/World/Station/Fruit/*")
    assert bodies.count == 36
    index = bodies.prim_paths.index(path)
    frames = [bodies.get_transforms().cpu().numpy().copy()]
    for _ in range(hz):
        sim.step(render=False)
        frames.append(bodies.get_transforms().cpu().numpy().copy())
    frames = np.stack(frames)
    drop = frames[0, index, 2] - frames[-1, index, 2]
    final_speed = float(bodies.get_velocities()[index, :3].norm())
    assert np.isfinite(frames).all() and .085 < drop < .12 and final_speed < .02, (drop, final_speed)
    out = root/"results/inspection_drop_240hz.npz"
    np.savez_compressed(out, poses=frames, hz=hz, paths=[p.rsplit("/", 1)[1] for p in bodies.prim_paths])
    print(f"Saved {len(frames)} frames for {bodies.count} bodies, TS-F021 drop {drop:.5f} m, final speed {final_speed:.6f} m/s", flush=True)


try:
    record()
except Exception:
    import os, traceback
    traceback.print_exc()
    os._exit(1)
app.close()
