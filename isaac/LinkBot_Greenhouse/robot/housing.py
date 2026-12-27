"""Reconstruct curved housing contact and open joint seats directly from CAD facets."""

from pathlib import Path
import json
from pxr import Usd, UsdShade
from build import ROWS, owner, UP, mesh_at, usdmesh, collider
from contact_mesh import author

HERE = Path(__file__).resolve().parent


def build():
    src = Usd.Stage.Open(str(HERE / "linkbot.usda"))
    out = Usd.Stage.CreateNew(str(HERE / "cad_housings.usdc"))
    out.GetRootLayer().subLayerPaths = ["linkbot.usda"]
    out.SetDefaultPrim(out.GetPrimAtPath("/Robot"))
    material = UsdShade.Material.Get(out, "/Robot/Materials/Housing")
    tip_names = set(json.loads((HERE / "parameters.json").read_text())["pads"])
    for n, r in ROWS.items():
        if n == "base_link" or r["marker"] or n in tip_names:
            continue
        root = "/Robot/" + owner(n) + ("/" + n if owner(n) != n else "") + "/Colliders"
        for p in src.GetPrimAtPath(root).GetChildren():
            out.OverridePrim(p.GetPath()).SetActive(False)
        mesh = mesh_at(UP / r["file"])
        # A centimetre cell follows arm curvature; near the hand and the wrist use smaller cells.
        span = max(mesh.extents)
        pitch = max(0.0032, min(0.016, span * 0.065))
        count = author(
            out,
            root + "/ShellContact",
            mesh,
            material,
            pitch,
            usdmesh,
            collider,
            depth=0.00018,
            connected=True,
        )
        print(n, pitch, count, flush=True)
    out.GetRootLayer().Save()


if __name__ == "__main__":
    build()
