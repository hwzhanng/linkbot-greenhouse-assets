"""Construct a free-standing, braked version from the separate CAD components of the base."""

from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError
from pxr import Usd, UsdGeom as G, UsdPhysics as P, UsdShade, Sdf

ROOT = Path(__file__).resolve().parent


def build():
    inv = json.loads((ROOT / "rebuilt/inventory.json").read_text())["links"]
    rec = next(r for r in inv if r["name"] == "base_link")
    source = ROOT / "rebuilt/base_link.stl"
    m = trimesh.load_mesh(source)
    stage = Usd.Stage.CreateNew(str(ROOT / "robot/free_robot.usda"))
    robot = G.Xform.Define(stage, "/Robot").GetPrim()
    robot.GetReferences().AddReference("LinkBot_Tomato.usdc")
    stage.SetDefaultPrim(robot)
    G.SetStageMetersPerUnit(stage, 1.0)
    G.SetStageUpAxis(stage, "Z")
    stage.OverridePrim("/Robot/Joints/Mount").SetActive(False)
    stage.OverridePrim("/Robot/StaticPedestal").SetActive(False)
    geom = Usd.Stage.CreateNew(str(ROOT / "robot/base_support.usdc"))
    group = G.Xform.Define(geom, "/Collision").GetPrim()
    geom.SetDefaultPrim(group)
    foot = UsdShade.Material.Define(geom, "/Collision/Rubber")
    mat = P.MaterialAPI.Apply(foot.GetPrim())
    mat.CreateStaticFrictionAttr(0.65)
    mat.CreateDynamicFrictionAttr(0.50)
    mat.CreateRestitutionAttr(0.03)
    hard = UsdShade.Material.Define(geom, "/Collision/Frame")
    mat = P.MaterialAPI.Apply(hard.GetPrim())
    mat.CreateStaticFrictionAttr(0.40)
    mat.CreateDynamicFrictionAttr(0.30)
    mat.CreateRestitutionAttr(0.03)
    count = 0
    supports = []
    for comp in m.split(only_watertight=False):
        points = np.unique(comp.vertices, axis=0)
        if len(points) < 4:
            continue
        try:
            hull = ConvexHull(points)
        except QhullError:
            continue
        if hull.volume < 1e-9:
            continue
        # The four lowest curved treads are geometrically distinct from the leveling feet.
        wheel = comp.bounds[0, 2] < -1.249
        mesh = G.Mesh.Define(
            geom, f"/Collision/{'Tread' if wheel else 'Frame'}_{count}"
        )
        idx = np.unique(hull.simplices)
        mesh.CreatePointsAttr(points[idx].astype("f"))
        mesh.CreateFaceVertexCountsAttr([3] * len(hull.simplices))
        faces = hull.simplices.copy()
        corners = points[faces]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        flip = (normals * hull.equations[:, :3]).sum(1) < 0
        faces[flip] = faces[flip][:, [0, 2, 1]]
        mesh.CreateFaceVertexIndicesAttr(
            np.searchsorted(idx, faces).reshape(-1).astype("i")
        )
        prim = mesh.GetPrim()
        P.CollisionAPI.Apply(prim)
        P.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.0005)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            foot if wheel else hard, materialPurpose="physics"
        )
        G.Imageable(prim).MakeInvisible()
        if wheel:
            supports.append(comp.bounds.tolist())
        count += 1
    assert len(supports) == 4
    geom.GetRootLayer().Save()
    stage.DefinePrim(
        "/Robot/base_link/BaseCollisions", "Xform"
    ).GetReferences().AddReference("base_support.usdc")
    stage.GetRootLayer().Save()
    (ROOT / "results/base_geometry.json").write_text(
        json.dumps(
            dict(hulls=count, wheel_bounds_m=supports, source_sha256=rec["sha256"]),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
