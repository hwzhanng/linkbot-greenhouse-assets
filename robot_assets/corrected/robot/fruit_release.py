"""Publish the finite-size tomato contact geometry as a single SI robot USD."""

from pathlib import Path
import json
from pxr import Usd, UsdGeom, UsdPhysics
from si_export import canonical, digest

D = Path(__file__).resolve().parent


def build():
    src = D / "finite_tip.usdc"
    dst = D / "LinkBot_Tomato.usdc"
    tmp = D / "LinkBot_Tomato.tmp.usdc"
    composed = Usd.Stage.Open(str(src))
    source_layers = {
        Path(l.realPath).name: digest(Path(l.realPath))
        for l in composed.GetUsedLayers()
        if l.realPath
    }
    flat = composed.Flatten(addSourceFileComment=False)
    stage = Usd.Stage.Open(flat)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    flat.Export(str(tmp))
    expected, actual = canonical(src), canonical(tmp)
    assert actual == expected, "Collision or articulation changed upon flattening"
    tmp.replace(dst)
    check = Usd.Stage.Open(str(dst))
    assert len([l for l in check.GetUsedLayers() if l.realPath]) == 1
    report = dict(
        fixture=src.name,
        fixture_sha256=digest(src),
        source_layers=source_layers,
        release=dst.name,
        release_sha256=digest(dst),
        flattened_world_metres_z_up_sha256=actual,
        equal_composed_scene=True,
    )
    (D / "fruit_equivalence.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    build()
