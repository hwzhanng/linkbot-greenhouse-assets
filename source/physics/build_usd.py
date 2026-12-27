"""Build metric, Z-up USD scenes from Blender mesh samples."""
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import trimesh

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
OUT = HERE / "scenes"
CFG = json.loads((HERE / "parameters.json").read_text())
OUT.mkdir(exist_ok=True)


def vec(values):
    return Gf.Vec3f(*map(float, values))


def attr(prim, name, type_name, value):
    prim.CreateAttribute(name, type_name, custom=False).Set(value)


def triangle_mesh(stage, path, points, triangles):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(points, dtype=np.float32)))
    mesh.CreateExtentAttr([vec(points.min(axis=0)), vec(points.max(axis=0))])
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(triangles), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(triangles, dtype=np.int32).flatten()))
    return mesh


def collider(prim, material, approximation):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    if approximation == "convexHull":
        prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
        attr(prim, "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, 128)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    attr(prim, "physxCollision:contactOffset", Sdf.ValueTypeNames.Float, CFG["contact_offset_m"])
    attr(prim, "physxCollision:restOffset", Sdf.ValueTypeNames.Float, CFG["rest_offset_m"])
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def body_path(name):
    return "/Asset/Fruit/" + Tf.MakeValidIdentifier(name)


def body_physics(stage, path, points, faces, material):
    bulk = trimesh.Trimesh(points, faces, process=False)
    bulk.remove_unreferenced_vertices()
    assert bulk.is_watertight and bulk.is_winding_consistent and bulk.volume > 0, path
    density = CFG["density_kg_m3"]
    eig, axes = np.linalg.eigh(bulk.moment_inertia * density)
    assert eig.min() > 0
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    q = Rotation.from_matrix(axes).as_quat()
    prim = stage.GetPrimAtPath(path)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(bulk.volume * density)
    mass.CreateCenterOfMassAttr(vec(bulk.center_mass))
    mass.CreateDiagonalInertiaAttr(vec(eig))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), vec(q[:3])))
    # Split the skin into azimuthal sectors. Including all vertices of each
    # assigned triangle avoids gaps along sector boundaries. Interior seams overlap.
    # Index by original faces, since trimesh compacted the bulk vertex array.
    centroids = points[faces].mean(axis=1) - bulk.center_mass
    angle = np.arctan2(centroids[:, 1], centroids[:, 0])
    sectors = np.floor((angle + np.pi)*(8/(2*np.pi))).astype(int) % 8
    proxies = []
    for sector in range(8):
        skin = points[np.unique(faces[sectors == sector])]
        shell = np.vstack((skin, bulk.center_mass))
        p, triangles, deficit = limited_hull(shell)
        proxy = triangle_mesh(stage, path+f"/SkinCollider{sector}", p, triangles)
        proxy.CreatePurposeAttr("guide")
        collider(proxy.GetPrim(), material, "convexHull")
        proxies.append((len(p), deficit))
    return {"mass_kg": float(bulk.volume*density), "center_of_mass_m": bulk.center_mass.tolist(),
            "inertia_kg_m2": eig.tolist(), "proxy_vertices": [v for v, _ in proxies],
            "max_outside_plane_m": float(max(d for _, d in proxies))}


def limited_hull(points):
    # Repeatedly insert the worst missed surface vertex. A budget below 128
    # leaves room for PhysX's 255-face limit per convex polyhedron.
    exact = ConvexHull(points)
    candidates = points[exact.vertices]
    directions = np.vstack((np.eye(3), -np.eye(3)))
    selected = list(np.unique(np.argmax(candidates @ directions.T, axis=0)))
    while True:
        p = candidates[selected]
        hull = ConvexHull(p)
        errors = (candidates @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1)
        worst = int(np.argmax(errors))
        if errors[worst] <= .00020 or len(selected) >= 120:
            break
        selected.append(worst)
    triangles = hull.simplices.copy()
    normal = np.cross(p[triangles[:, 1]]-p[triangles[:, 0]], p[triangles[:, 2]]-p[triangles[:, 0]])
    flip = (normal*hull.equations[:, :3]).sum(axis=1) < 0
    triangles[flip] = triangles[flip, ::-1]
    return p, triangles, errors[worst]


def filter_authored_intersections(stage, data):
    # Rigid fixtures retain their authored shape. Exempt only fixture/fruit
    # shapes already intersecting at rest, preserving tool contacts on both.
    fixtures = []
    shapes = []
    offsets = {body_path(name): np.asarray(info["center"]) for name, info in data["bodies"].items()}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        path = str(prim.GetPath())
        mesh = UsdGeom.Mesh(prim)
        p = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
        f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if "/Fixture/" in path:
            geom = trimesh.Trimesh(p, f, process=False)
            manager = trimesh.collision.CollisionManager()
            manager.add_object(path, geom)
            fixtures.append((path, geom.bounds, manager))
        else:
            p = p + offsets[path.rsplit("/", 1)[0]]
            hull = trimesh.convex.convex_hull(p)
            shapes.append((prim, hull))
    pairs = []
    for prim, hull in shapes:
        for path, bounds, manager in fixtures:
            if np.any(hull.bounds[0] > bounds[1]) or np.any(hull.bounds[1] < bounds[0]):
                continue
            if manager.in_collision_single(hull):
                rel = UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
                rel.AddTarget(path)
                pairs.append([str(prim.GetPath()), path])
    return pairs


def build(key):
    data = json.loads((BUILD/(key+".json")).read_text())
    stage = Usd.Stage.CreateNew(str(OUT/(key+".usdc")))
    root = UsdGeom.Xform.Define(stage, "/Asset")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
    material = UsdShade.Material.Define(stage, "/Asset/ContactMaterial")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(CFG["static_friction"])
    mat.CreateDynamicFrictionAttr(CFG["dynamic_friction"])
    mat.CreateRestitutionAttr(CFG["restitution"])
    stats = {}
    for name, record in data["bodies"].items():
        path = body_path(name)
        body = UsdGeom.Xform.Define(stage, path)
        body.AddTranslateOp().Set(Gf.Vec3d(*record["center"]))
        body.GetPrim().SetDisplayName(name)
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        body.GetPrim().AddAppliedSchema("PhysxRigidBodyAPI")
        for kind in ["position", "velocity"]:
            attr(body.GetPrim(), "physxRigidBody:solver"+kind.title()+"IterationCount",
                 Sdf.ValueTypeNames.Int, CFG["solver_"+kind+"_iterations"])
        if "anchor" in record:
            local_id = path.split("/")[-1]
            anchor = UsdGeom.Xform.Define(stage, "/Asset/Attachments/"+local_id)
            anchor.AddTranslateOp().Set(Gf.Vec3d(*record["anchor"]))
            # Stationary attachment in the local prim frame, including when the
            # asset is referenced under a translated/rotated parent.
            anchor_prim = anchor.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(anchor_prim)
            anchor_prim.AddAppliedSchema("PhysxRigidBodyAPI")
            attr(anchor_prim, "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, True)
            for axis in ("lockedPosAxis", "lockedRotAxis"):
                attr(anchor_prim, "physxRigidBody:"+axis, Sdf.ValueTypeNames.Int, 7)
            support_mass = UsdPhysics.MassAPI.Apply(anchor_prim)
            support_mass.CreateMassAttr(1.0)
            support_mass.CreateDiagonalInertiaAttr(vec([.01]*3))
            joint = UsdPhysics.FixedJoint.Define(stage, "/Asset/Joints/"+local_id)
            joint.CreateBody0Rel().SetTargets([anchor.GetPath()])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(vec([0, 0, 0]))
            joint.CreateLocalPos1Attr(vec(np.subtract(record["anchor"], record["center"])))
            joint.CreateBreakForceAttr(CFG["break_force_N"])
            joint.CreateBreakTorqueAttr(CFG["break_torque_Nm"])

    with np.load(BUILD/(key+".npz")) as arrays:
        for i, part in enumerate(data["parts"]):
            points, faces, slots = (arrays[str(i)+suffix] for suffix in "ptm")
            body = part["body"]
            parent = body_path(body) if body else "/Asset/Fixture"
            path = parent+"/M"+str(i)+"_"+Tf.MakeValidIdentifier(part["name"])
            mesh = triangle_mesh(stage, path, points, faces)
            mesh.GetPrim().SetDisplayName(part["name"])
            colors = np.asarray(part["colors"] or [[.4]*3], dtype="f")
            color = mesh.CreateDisplayColorPrimvar("uniform")
            color.Set(Vt.Vec3fArray.FromNumpy(colors))
            color.SetIndices(Vt.IntArray.FromNumpy(slots))
            if part["pericarp"]:
                stats[body] = body_physics(stage, parent, points, faces[slots == 0], material)
            elif not body and (key == "sorting" or part["name"].startswith(
                    ("Peduncle", "Leader", "Axillary", "Compound leaf", "Coir slab", "Split sleeve"))):
                keep = np.array(["trichom" not in m.lower() for m in part["materials"]], dtype=bool)
                if len(keep) and not keep.all():
                    proxy = triangle_mesh(stage, path+"_collision", points, faces[keep[slots]])
                    proxy.CreatePurposeAttr("guide")
                else:
                    proxy = mesh
                collider(proxy.GetPrim(), material, "none")
            elif body and "pedicel" in part["name"].lower() and "hair" not in part["name"].lower():
                collider(mesh.GetPrim(), material, "convexHull")
    assert stats.keys() == data["bodies"].keys()
    if any("anchor" in info for info in data["bodies"].values()):
        pairs = filter_authored_intersections(stage, data)
        (OUT/(key+"_rest_intersections.json")).write_text(json.dumps(pairs, indent=2))
    stage.GetRootLayer().Save()
    return stats


if __name__ == "__main__":
    report = {key: build(key) for key in json.loads((BUILD/"inventory.json").read_text())}
    (OUT/"mass_properties.json").write_text(json.dumps(report, indent=2))
