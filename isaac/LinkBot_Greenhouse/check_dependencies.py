"""Verify packaged USD layer and texture dependencies resolve inside the release."""

import argparse
import json
from pathlib import Path
from pxr import Sdf, UsdUtils

HERE = Path(__file__).resolve().parent


def run(root):
    report = {}
    for rel in (
        "robot/standalone.usda",
        "robot/free_robot.usda",
        "robot/compliant_mast.usda",
        "physics/scenes/greenhouse_hand_standalone.usda",
    ):
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(
            Sdf.AssetPath(str(root / rel))
        )
        paths = [Path(layer.realPath).resolve() for layer in layers if layer.realPath]
        paths += [Path(p).resolve() for p in assets]
        outside = [str(p) for p in paths if not p.is_relative_to(root)]
        missing = [str(p) for p in paths if not p.is_file()]
        report[rel] = dict(
            layers=len(layers),
            files=len(assets),
            unresolved=list(map(str, unresolved)),
            outside=outside,
            missing=missing,
        )
        if missing or outside or unresolved:
            raise ValueError(report[rel])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = json.dumps(run(args.root.resolve()), indent=2) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        print(result, end="")
