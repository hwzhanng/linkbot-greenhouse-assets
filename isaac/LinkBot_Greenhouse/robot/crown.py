"""Join the contiguous outer bearing surface so friction contacts cross no cell seams."""

from pathlib import Path
import json
import os
import numpy as np
from shapely.geometry import MultiPoint
from shapely.ops import unary_union
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from build import usdmesh, collider
from pad_mesh import add_hull

HERE = Path(__file__).resolve().parent
THICKNESS = 0.00045


def patches(cells, axes):
    # A single convex skin spanning a groove produces false hits. Merge cells only
    # when their combined footprint also covers the space between them.
    outlines = [MultiPoint(points @ axes.T).convex_hull for points in cells]
    centers = np.array([np.mean(v @ axes.T, axis=0) for v in cells])

    def area(ids):
        return unary_union([outlines[i] for i in ids])

    def split(ids):
        region = area(ids)
        if len(ids) < 3 or region.buffer(
            float(os.environ.get("LINKBOT_EDGE_BLEND_M", ".000055"))
        ).covers(region.convex_hull):
            yield np.vstack([cells[i] for i in ids])
            return
        plans = []
        for axis in range(2):
            order = np.array(ids)[np.argsort(centers[ids, axis])]
            for frac in (0.30, 0.5, 0.70):
                cut = max(1, min(len(order) - 1, round(len(order) * frac)))
                left, right = order[:cut], order[cut:]
                score = sum(area(group).convex_hull.area for group in (left, right))
                plans.append((score, left, right))
        _, left, right = min(plans, key=lambda p: p[0])
        yield from split(left)
        yield from split(right)

    yield from split(np.arange(len(cells)))


def build():
    source = Usd.Stage.Open(str(HERE / "robot.usda"))
    stage = Usd.Stage.CreateNew(
        str(HERE / os.environ.get("LINKBOT_SKIN", "segmented.usdc"))
    )
    stage.GetRootLayer().subLayerPaths = ["robot.usda"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Robot"))
    mat = UsdShade.Material.Get(stage, "/Robot/Materials/DragonSkin30")
    pads = json.loads((HERE / "parameters.json").read_text())["pads"]
    for name, p in pads.items():
        normal = np.array(p["normal"])
        root = "/Robot/" + name + "_pad"
        cells = []
        for shape in source.GetPrimAtPath(root).GetChildren():
            if not shape.HasAPI(UsdPhysics.CollisionAPI):
                continue
            mesh = UsdGeom.Mesh(shape)
            h = np.array(UsdGeom.Xformable(shape).GetLocalTransformation())
            v = np.array(mesh.GetPointsAttr().Get()) @ h[:3, :3] + h[3, :3]
            faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            cells.append((shape.GetName(), v, faces))
        cut = max((v @ normal).max() for _, v, _ in cells) - THICKNESS
        cap = []
        for label, v, f in cells:
            depth = v @ normal - cut
            if np.max(depth) < 1e-8:
                continue
            stage.OverridePrim(root + "/" + label).SetActive(False)
            a, b = (
                np.concatenate((f[:, 0], f[:, 1], f[:, 2])),
                np.concatenate((f[:, 1], f[:, 2], f[:, 0])),
            )
            ids = depth[a] * depth[b] < 0
            a, b = a[ids], b[ids]
            line = v[a] + (v[b] - v[a]) * (depth[a] / (depth[a] - depth[b]))[:, None]
            cap.append(np.vstack([v[depth >= 0], line]))
            cloud = np.vstack([v[depth <= 0], line])
            if len(cloud) >= 4:
                add_hull(stage, root + "/Cut_" + label, cloud, usdmesh, mat, collider)
        axes = np.array([p["width"], p["length"]])
        for i, part in enumerate(patches(cap, axes)):
            add_hull(
                stage, root + f"/BearingSurface{i:03}", part, usdmesh, mat, collider
            )
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    build()
