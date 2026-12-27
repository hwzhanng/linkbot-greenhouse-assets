"""Join the verified bearing patches to exterior-only sidewalls, leaving the interior free of seams."""

from pathlib import Path
import json
import numpy as np
from pxr import Usd, UsdGeom as G, UsdPhysics as P, UsdShade
from build import usdmesh, collider
from pad_mesh import add_hull

D = Path(__file__).resolve().parent


def geometry(prim):
    g = G.Mesh(prim)
    h = np.array(G.Xformable(prim).GetLocalTransformation())
    v = np.array(g.GetPointsAttr().Get()) @ h[:3, :3] + h[3, :3]
    faces = np.array(g.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    return v, faces


def build():
    base = Usd.Stage.Open(str(D / "tip_exterior.usdc"))
    crowns = Usd.Stage.Open(str(D / "segmented.usdc"))
    dst = Usd.Stage.CreateNew(str(D / "digit_skin.usdc"))
    dst.GetRootLayer().subLayerPaths = ["tip_exterior.usdc"]
    dst.SetDefaultPrim(dst.GetPrimAtPath("/Robot"))
    mat = UsdShade.Material.Get(dst, "/Robot/Materials/DragonSkin30")
    for n, spec in json.loads((D / "parameters.json").read_text())["pads"].items():
        normal = np.array(spec["normal"])
        root = "/Robot/" + n + "_pad"
        patches = [
            p
            for p in crowns.GetPrimAtPath(root).GetChildren()
            if p.GetName().startswith("BearingSurface")
        ]
        cut = min((geometry(p)[0] @ normal).min() for p in patches)
        for p in base.GetPrimAtPath(root).GetChildren():
            if not p.HasAPI(P.CollisionAPI):
                continue
            v, f = geometry(p)
            height = v @ normal - cut
            if np.max(height) <= 0:
                continue
            dst.OverridePrim(p.GetPath()).SetActive(False)
            a, b = (
                np.concatenate((f[:, 0], f[:, 1], f[:, 2])),
                np.concatenate((f[:, 1], f[:, 2], f[:, 0])),
            )
            valid = height[a] * height[b] < 0
            a, b = a[valid], b[valid]
            line = v[a] + (v[b] - v[a]) * (height[a] / (height[a] - height[b]))[:, None]
            cloud = np.vstack([v[height <= 0], line])
            if len(cloud) >= 4:
                add_hull(
                    dst, root + "/Trim" + p.GetName(), cloud, usdmesh, mat, collider
                )
        for patch in patches:
            dst.OverridePrim(patch.GetPath()).SetActive(True)
    dst.GetRootLayer().Save()


if __name__ == "__main__":
    build()
