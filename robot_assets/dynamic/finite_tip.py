"""Finite-size contact comparison with two continuous convex tissue-facing rigid components."""

from pathlib import Path
import json
import numpy as np
from pxr import Usd, UsdPhysics as P, UsdShade
from build import mesh_at, UP, ROWS, usdmesh, collider
from pad_mesh import add_hull

D = Path(__file__).resolve().parent


def build():
    src = Usd.Stage.Open(str(D / "LinkBot.usdc"))
    out = Usd.Stage.CreateNew(str(D / "finite_tip.usdc"))
    out.GetRootLayer().subLayerPaths = ["LinkBot.usdc"]
    out.SetDefaultPrim(out.GetPrimAtPath("/Robot"))
    for n, p in json.loads((D / "parameters.json").read_text())["pads"].items():
        mesh = mesh_at(UP / ROWS[n]["file"])
        v = mesh.vertices
        f = mesh.faces
        side = v @ np.array(p["normal"]) - p["split_m"]
        a, b = (
            np.concatenate((f[:, 0], f[:, 1], f[:, 2])),
            np.concatenate((f[:, 1], f[:, 2], f[:, 0])),
        )
        ok = side[a] * side[b] < 0
        a, b = a[ok], b[ok]
        seam = v[a] + (v[b] - v[a]) * (side[a] / (side[a] - side[b]))[:, None]
        for actual, mask, mname in [
            (n, side <= 0, "Housing"),
            (n + "_pad", side >= 0, "DragonSkin30"),
        ]:
            root = "/Robot/" + actual
            for old in src.GetPrimAtPath(root).GetChildren():
                if old.HasAPI(P.CollisionAPI):
                    out.OverridePrim(old.GetPath()).SetActive(False)
            add_hull(
                out,
                root + "/OuterSupport",
                np.vstack((v[mask], seam)),
                usdmesh,
                UsdShade.Material.Get(out, "/Robot/Materials/" + mname),
                collider,
            )
    out.GetRootLayer().Save()


if __name__ == "__main__":
    build()
