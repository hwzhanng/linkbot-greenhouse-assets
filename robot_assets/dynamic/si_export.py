"""Ship an explicitly metre/Z-up USD and prove equivalence in the SI physics stage."""

import hashlib
import json
from pathlib import Path
import shutil
from pxr import Usd, UsdGeom, UsdPhysics

D = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(source):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    root.GetReferences().AddReference(str(source), "/Robot")
    stage.SetDefaultPrim(root)
    return hashlib.sha256(
        stage.Flatten(addSourceFileComment=False).ExportToString().encode()
    ).hexdigest()


def build():
    fixture = D / "LinkBot.usdc"
    release = D / "LinkBot_SI.usdc"
    staged = D / "LinkBot_SI.tmp.usdc"
    shutil.copyfile(fixture, staged)
    scene = Usd.Stage.Open(str(staged))
    UsdGeom.SetStageMetersPerUnit(scene, 1.0)
    UsdGeom.SetStageUpAxis(scene, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(scene, 1.0)
    scene.GetRootLayer().Save()
    del scene
    lhs, rhs = canonical(fixture), canonical(staged)
    if lhs != rhs:
        raise RuntimeError("Prim tree changed on SI-stage composition")
    staged.replace(release)
    report = {
        "fixture": fixture.name,
        "fixture_sha256": digest(fixture),
        "release": release.name,
        "release_sha256": digest(release),
        "flattened_world_metres_z_up_sha256": rhs,
        "equal_composed_scene": True,
    }
    (D / "si_equivalence.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    build()
