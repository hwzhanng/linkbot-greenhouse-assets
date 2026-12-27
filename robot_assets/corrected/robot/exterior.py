"""Build contacts only from the exposed CAD faces of each distal link (no buried pad/bone partition)."""

import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdPhysics as P, UsdShade
from build import ROWS, UP, mesh_at, usdmesh, collider
from contact_mesh import author

D = Path(__file__).resolve().parent


def build():
    source = Usd.Stage.Open(str(D / "precision.usda"))
    out = Usd.Stage.CreateNew(str(D / "tip_exterior.usdc"))
    out.GetRootLayer().subLayerPaths = ["precision.usda"]
    out.SetDefaultPrim(out.GetPrimAtPath("/Robot"))
    spec = json.loads((D / "parameters.json").read_text())
    mats = [
        UsdShade.Material.Get(out, "/Robot/Materials/" + m)
        for m in ("Housing", "DragonSkin30")
    ]
    for n, p in spec["pads"].items():
        mesh = mesh_at(UP / ROWS[n]["file"])
        normal = np.array(p["normal"])
        mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
        centers = mesh.triangles_center
        normals = mesh.face_normals
        origins = centers + normals * 0.12
        hits, idx, _ = mesh.ray.intersects_location(
            origins, -normals, multiple_hits=False
        )
        exposed = np.zeros(len(centers), bool)
        exposed[idx] = np.linalg.norm(hits - centers[idx], axis=1) < 0.00018
        skin = centers @ normal >= p["split_m"]
        for ispad, who in enumerate((n, n + "_pad")):
            root = "/Robot/" + who
            for old in source.GetPrimAtPath(root).GetChildren():
                if old.HasAPI(P.CollisionAPI):
                    out.OverridePrim(old.GetPath()).SetActive(False)
            sub = mesh.submesh(
                [np.where(exposed & (skin == bool(ispad)))[0]], append=True
            )
            # The shape compiler consumes direct children when instantiating a coupon.
            count = author(
                out,
                root,
                sub,
                mats[ispad],
                0.0028,
                usdmesh,
                collider,
                depth=0.00010,
                connected=True,
                label="Outer",
            )
            print(who, count, flush=True)
    out.GetRootLayer().Save()


if __name__ == "__main__":
    build()
