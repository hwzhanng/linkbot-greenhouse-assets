"""Freeze relative asset dependencies and authoritative inputs used for this release."""

from hashlib import sha256
import json
from pathlib import Path
import os
from pxr import Usd, UsdGeom, UsdPhysics

D = Path(__file__).resolve().parent
A = D.parent
C = Path(os.environ.get("LINKBOT_CROP", "/home/descfly/linkagent/physics"))


def h(p):
    return sha256(p.read_bytes()).hexdigest()


def run():
    names = [
        "LinkBot_Tomato.usdc",
        "LinkBot_SI.usdc",
        "LinkBot.usdc",
        "precision.usda",
        "linkbot.usda",
        "standalone.usda",
    ]
    products = {}
    for n in names:
        stage = Usd.Stage.Open(str(D / n))
        layers = [Path(x.realPath) for x in stage.GetUsedLayers() if x.realPath]
        products[n] = dict(
            default_prim=str(stage.GetDefaultPrim().GetPath()),
            up_axis=str(UsdGeom.GetStageUpAxis(stage)),
            m_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
            kg_per_unit=UsdPhysics.GetStageKilogramsPerUnit(stage),
            rigid_bodies=sum(
                p.HasAPI(UsdPhysics.RigidBodyAPI) for p in stage.Traverse()
            ),
            collision_shapes=sum(
                p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()
            ),
            dependencies={str(p.relative_to(A)): h(p) for p in sorted(layers)},
        )
    # Values and behavior used by the model are kept distinct from simulator binaries.
    inputs = [
        "canopy_parameters.json",
        "parameters.json",
        "harvest_parameters.json",
        "fruit_elasticity.json",
        "canopy_fracture.py",
        "stem_response.py",
        "crop_recontact.py",
        "hand_greenhouse.py",
        "fruit_contact.py",
        "build/canopy_organs.json",
        "build/canopy_physics_values.json",
        "scenes/greenhouse_hand.usda",
        "results/harvest/camera/R02-P03_v0.jpg",
        "results/harvest/camera/R02-P03_v0.npz",
    ]
    manifest = dict(
        upstream_sha=json.loads((D / "parameters.json").read_text())["source"],
        products=products,
        physics_sources={i: h(C / i) for i in inputs},
        parameters_sha256=h(D / "parameters.json"),
    )
    (D / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    run()
