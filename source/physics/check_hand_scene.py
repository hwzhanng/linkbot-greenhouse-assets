"""Open the delivered native hand scene in Isaac Lab and verify the live PhysX actors."""

import argparse, json, os
from pathlib import Path
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--scene", choices=["greenhouse_hand"], default="greenhouse_hand")
p.add_argument("--hz", type=int, default=480)
p.add_argument("--steps", type=int, default=96)
AppLauncher.add_app_launcher_args(p)
p.set_defaults(device="cpu")
args = p.parse_args()
app = AppLauncher(args).app
import numpy as np
from isaaclab.sim import SimulationCfg, SimulationContext
from hand_greenhouse import add_greenhouse, CanopyInteraction

root = Path(__file__).resolve().parent


def check():
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(root / "scenes/greenhouse_hand.usda"))
    version = Path(layer.subLayerPaths[0]).parent.name
    sim = SimulationContext(SimulationCfg(dt=1 / args.hz, device=args.device))
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    add_greenhouse(sim.stage)
    print("Composed native layers", flush=True)
    sim.reset()
    v = sim.physics_sim_view
    shell = v.create_rigid_body_view("/World/Crop/SoftFruit/*/Patch*")
    cores = v.create_rigid_body_view("/World/Crop/Context/SimFruit/*")
    station = v.create_rigid_body_view("/World/Crop/Station/Fruit/*")
    assert (shell.count, cores.count, station.count) == (78728, 2992, 36)
    before = cores.get_transforms()[:, :3].cpu().numpy().copy()
    patch0 = shell.get_transforms()[:, :3].cpu().numpy().copy()
    crop = CanopyInteraction(sim)
    print("Attached fruit surfaces to the truss and fracture callbacks", flush=True)
    for i in range(args.steps):
        crop.step()
        if i in (0, 23, 47):
            print(f"Stepped {i + 1}/{args.steps}", flush=True)
    after = cores.get_transforms()[:, :3].cpu().numpy().copy()
    assert (
        np.isfinite(after).all()
        and np.isfinite(shell.get_transforms().cpu().numpy()).all()
    )
    rep = dict(
        asset_version=version,
        hz=args.hz,
        steps=args.steps,
        device=args.device,
        patch_actors=shell.count,
        on_vine_actors=cores.count,
        station_actors=station.count,
        max_patch_motion_m=float(
            np.linalg.norm(
                shell.get_transforms()[:, :3].cpu().numpy() - patch0, axis=1
            ).max()
        ),
        max_center_motion_m=float(np.linalg.norm(after - before, axis=1).max()),
    )
    rep["ruptures_at_rest"] = int((~crop.fracture.active).sum().item())
    rep["active_trusses"] = len(crop.flexure.base)
    crop.close()
    print(rep, flush=True)
    (root / "results/hand_contact/full_scene.json").write_text(
        json.dumps(rep, indent=2)
    )


try:
    check()
except Exception:
    import traceback, sys

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
