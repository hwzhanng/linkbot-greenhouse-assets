"""Check native mass properties and fixed-mount right-arm motion with a known wrist load."""

import argparse
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--asset-dir", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app


def run():
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaacsim.core.utils.stage import open_stage

    folder = args.asset_dir.resolve()
    sys.path.insert(0, str(folder))
    from robot import Robot

    spec = json.loads((folder / "parameters.json").read_text())["rigid_bodies"]
    assert open_stage(str(folder / "standalone.usda"))
    cfg = SimulationCfg(dt=1 / 960, device="cpu", physics_prim_path="/World/Physics")
    cfg.physx.enable_external_forces_every_iteration = True
    cfg.physx.friction_offset_threshold = 0.001
    cfg.physx.friction_correlation_distance = 0.001
    sim = SimulationContext(cfg)
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    view = robot.view
    links = list(view.shared_metatype.link_names)
    base = links.index("base_link")
    right = links.index("right_hand_base_link")

    def arr(x):
        return x[0].detach().cpu().numpy().astype(float)

    def snapshot():
        masses = arr(view.get_masses())
        centers = arr(view.get_coms())[:, :3]
        moments = arr(view.get_inertias()).reshape(-1, 3, 3)
        poses = arr(view.get_link_transforms())
        whole = (
            masses[:, None]
            * (Rotation.from_quat(poses[:, 3:]).apply(centers) + poses[:, :3])
        ).sum(0) / masses.sum()
        np.testing.assert_allclose(
            masses, [spec[n]["mass"] for n in links], rtol=1e-6, atol=2e-8
        )
        np.testing.assert_allclose(centers, [spec[n]["com"] for n in links], atol=2e-6)
        np.testing.assert_allclose(
            moments, [spec[n]["inertia"] for n in links], atol=5e-6
        )
        return dict(
            total_kg=float(masses.sum()),
            base_kg=float(masses[base]),
            base_com_m=centers[base].tolist(),
            base_inertia_kg_m2=moments[base].tolist(),
            whole_world_com_m=whole.tolist(),
        )

    initial = snapshot()
    home = robot.home.clone()
    slot = robot.active.index("R4_Joint")
    force = torch.zeros((1, len(links), 3), device=robot.device)
    force[0, right, 2] = -10.0
    command_trace = []
    qs = []
    wrists = []
    gravity = []
    matrix = []
    for i in range(256):
        command = home.clone()
        command[slot] += 0.1 * min((i + 1) / 96, 1.0)
        robot.command(command)
        if 96 <= i < 192:
            view.apply_forces_and_torques_at_position(
                force, None, None, robot.index, True
            )
        sim.step(render=False)
        command_trace.append(command.cpu().numpy().copy())
        qs.append(arr(view.get_dof_positions()))
        wrists.append(arr(view.get_link_incoming_joint_force())[right])
        gravity.append(arr(view.get_gravity_compensation_forces()))
        if i in (0, 95, 191, 255):
            matrix.append(arr(view.get_generalized_mass_matrices()))
    final = snapshot()
    assert np.isfinite(qs).all()
    trace = args.output.with_suffix(".npz")
    np.savez_compressed(
        trace,
        commands=command_trace,
        q=qs,
        wrist=wrists,
        gravity=gravity,
        mass_matrix=matrix,
        names=robot.names,
        wrist_load_steps=np.array([96, 192]),
    )
    args.output.write_text(
        json.dumps(
            dict(
                asset_sha256=hashlib.sha256(
                    (folder / "LinkBot_Tomato.usdc").read_bytes()
                ).hexdigest(),
                dt=sim.get_physics_dt(),
                steps=len(qs),
                rigid_links=len(links),
                dofs=len(robot.names),
                active=len(robot.active),
                wrist_world_force_N=[0, 0, -10],
                load_interval_steps=[96, 192],
                initial=initial,
                end=final,
                R4_end_rad=float(qs[-1][robot.names.index("R4_Joint")]),
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
