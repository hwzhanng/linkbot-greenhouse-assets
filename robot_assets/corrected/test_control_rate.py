"""Holding targets at 30 and 60 Hz must produce the same 960 Hz workcell trajectory."""

import json, os, sys, traceback
from pathlib import Path
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, device="cpu").app
HERE = Path(__file__).resolve().parent


def run():
    import torch
    from workcell import HarvestWorkcell

    motion = json.loads((HERE / "robot/fixture_mount.json").read_text())
    env = HarvestWorkcell("R02-P03", motion["base"], motion["mount_yaw_deg"], 30)
    q = env.robot.home.clone()
    idx = env.robot.active.index("R4_Joint")
    q[idx] += 0.03
    a = env.step(q)
    env.reset()
    # Two identical commands at the 60 Hz control boundary.
    env.substeps = 16
    env.step(q)
    b = env.step(q)
    errors = {k: float((a[k] - b[k]).abs().max()) for k in ("fruit_poses", "joints")}
    equal = bool(torch.equal(a["attached"], b["attached"]))
    (Path(os.environ["LINKBOT_RESULTS"]) / "control_rate.json").write_text(
        json.dumps(dict(max_errors=errors, attached_equal=equal, steps=32), indent=2)
        + "\n"
    )
    assert equal and errors["joints"] < 5e-5 and errors["fruit_poses"] < 2e-5, errors
    env.close()


try:
    run()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
