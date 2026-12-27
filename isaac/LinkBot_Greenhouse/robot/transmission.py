"""Author the production transmission layer and its matching parameter ledger."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASSIVE_INERTIA = 0.00005  # kg m² at each passive axis, an engineering prior


def write():
    dest = ROOT / "parameters.json"
    parameters = json.loads(dest.read_text())
    calibration = next(
        (ROOT.parent / "upstream").rglob("left_g20_motion_calibration_20260726.yaml")
    )
    pattern = r"(\d+):\s*\{joint:\s*(\w+),\s*raw_range:\s*\[(\d+),\s*(\d+)\],\s*deadband_raw:\s*(\d+)"
    for channel, name, lo, hi, deadband in re.findall(pattern, calibration.read_text()):
        for side in ("left", "right"):
            key = name.replace("left_", side + "_")
            parameters["joints"][key]["sdk_reference"] = dict(
                channel=int(channel),
                range_encoder_raw=[int(lo), int(hi)],
                deadband_encoder_raw=int(deadband),
                speed_source="left G20 firmware 1.0.10"
                + (" mirrored" if side == "right" else ""),
                command_interface="SI drive; raw encoder deadband retained as source evidence",
            )
    layer = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "Robot"',
        "    subLayers = [@robot.usdc@]",
        ")",
        'over "Robot"',
        "{",
        '    over "Joints"',
        "    {",
    ]
    for name, record in parameters["joints"].items():
        if record["mimic"]:
            record.setdefault("base_armature_kg_m2", record["armature_kg_m2"])
            record["armature_kg_m2"] = PASSIVE_INERTIA
            layer.extend(
                [
                    f'        over "{name}"',
                    "        {",
                    f"            float physxJoint:armature = {PASSIVE_INERTIA}",
                    "        }",
                ]
            )
    layer.extend(["    }", "}", ""])
    (ROOT / "robot.usda").write_text("\n".join(layer))
    parameters.update(
        entry="LinkBot_Tomato.usdc",
        passive_armature_source="Engineering sensitivity trial, reflected transmission inertia at passive axis. No hardware measurement.",
    )
    dest.write_text(json.dumps(parameters, indent=2) + "\n")


if __name__ == "__main__":
    write()
