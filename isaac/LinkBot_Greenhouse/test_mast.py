"""Compare a loaded compliant mast with the rectangular-tube cantilever solution."""

from pathlib import Path
import json, os, sys, traceback
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from harvest_context import HarvestContext, harvest_config
    from robot import Robot, spawn

    cfg = json.loads((HERE / "results/mast_model.json").read_text())
    sim = HarvestContext(harvest_config(gravity=(0.0, 0.0, 0.0)))
    os.environ["LINKBOT_ASSET"] = str(HERE / "robot/compliant_mast.usda")
    spawn(sim.stage)
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    v = robot.view
    carrier = sim.physics_sim_view.create_rigid_body_view(
        "/World/Robot/PedestalCarrier"
    )
    mass = float(v.get_masses().sum() + carrier.get_masses().sum())
    assert abs(mass - 70) < 2e-5 and not v.shared_metatype.fixed_base
    names = list(v.shared_metatype.link_names)
    base = names.index("base_link")
    tip = np.array(cfg["mid"])
    tip[2] += cfg["height_m"] * 0.5
    L = cfg["height_m"]
    E = cfg["young_Pa"]
    load = 100.0
    force = torch.zeros((1, len(names), 3))
    pos = force.clone()
    pos[0, base] = torch.tensor(tip, dtype=torch.float32)
    out = {}
    for axis, I in ((0, cfg["Iy_m4"]), (1, cfg["Ix_m4"])):
        measures = []
        for phase in (False, True):
            force.zero_()
            if phase:
                force[0, base, axis] = load
            points = []
            for i in range(200):
                robot.command(robot.home)
                if phase:
                    v.apply_forces_and_torques_at_position(
                        force, None, pos, robot.index, True
                    )
                sim.step(render=False)
                if i >= 150:
                    tr = v.get_link_transforms()[0, base].numpy()
                    points.append(tr[:3] + Rotation.from_quat(tr[3:]).apply(tip))
            measures.append(np.mean(points, axis=0))
        x = (measures[1] - measures[0])[axis]
        out["xy"[axis]] = dict(
            force_N=load,
            tip_motion_mm=x * 1000,
            beam_prediction_mm=1000 * load * L**3 / (3 * E * I),
        )
    (Path(os.environ["LINKBOT_RESULTS"]) / "mast.json").write_text(
        json.dumps(dict(mass_kg=mass, axes=out), indent=2) + "\n"
    )
    for row in out.values():
        np.testing.assert_allclose(
            row["tip_motion_mm"], row["beam_prediction_mm"], rtol=0.07
        )


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
