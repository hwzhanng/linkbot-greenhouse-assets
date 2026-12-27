"""Reconstruct the LinkBot contact geometry directly from pinned visual STLs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

HERE = Path(__file__).resolve().parent
UP = HERE / "upstream"
PIN = "be70bb422e9b6587c41fd0f3ed64cba85c5f9f39"
URDFS = UP / "botSDK/urdf"
PACKAGE = URDFS / "02_project_derived/ros2_packages/linkbot_bimanual_sdk_description"
MODEL = PACKAGE / "urdf/linkbot_bimanual_sdk_description.urdf"
OUT = HERE / "rebuilt"
WORK = HERE / ".work"
BASE = "/Robot"
TERMINALS = {"thumb_link5", "index_link4", "middle_link4", "ring_link4", "little_link4"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def mesh_at(path):
    # Weld STL facet vertices, retaining all source triangles for the drawing.
    return trimesh.load_mesh(path, process=True)


def urdf_transform(element):
    xyz = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(element.get("rpy", "0 0 0"), sep=" ")
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    m[:3, 3] = xyz
    return m


def bodies_and_joints():
    root = ET.parse(MODEL).getroot()
    joints = {}
    children = {}
    for j in root.findall("joint"):
        parent, child = (j.find(t).get("link") for t in ("parent", "child"))
        assert child not in children
        children[child] = (parent, urdf_transform(j.find("origin")))
        joints[j.get("name")] = dict(
            parent=parent,
            child=child,
            type=j.get("type"),
            origin=j.find("origin").attrib,
            axis=j.find("axis").get("xyz") if j.find("axis") is not None else None,
            mimic=j.find("mimic").attrib if j.find("mimic") is not None else None,
        )

    def world(name, seen):
        if name in seen:
            raise ValueError("Cyclic assembly")
        if name not in children:
            assert name == "base_link"
            return np.eye(4)
        parent, local = children[name]
        return world(parent, seen | {name}) @ local

    rows = []
    for link in root.findall("link"):
        name = link.get("name")
        visual = link.find("visual")
        geom = visual.find("geometry/mesh")
        prefix = "package://" + PACKAGE.name + "/"
        uri = geom.get("filename")
        assert (
            len(link.findall("visual")) == 1
            and uri.startswith(prefix)
            and geom.get("scale", "1 1 1") == "1 1 1"
        )
        assert np.allclose(urdf_transform(visual.find("origin")), np.eye(4))
        path = PACKAGE / uri[len(prefix) :]
        marker = name.split("_hand_")[-1] in TERMINALS
        if marker:
            assert all(j["parent"] != name for j in joints.values()) and any(
                j["type"] == "fixed" and j["child"] == name for j in joints.values()
            )
        color = visual.find("material/color")
        old_collisions = link.findall("collision")
        old_same = (
            len(old_collisions) == 1
            and old_collisions[0].find("geometry/mesh") is not None
            and old_collisions[0].find("geometry/mesh").attrib == geom.attrib
            and np.allclose(
                urdf_transform(old_collisions[0].find("origin")),
                urdf_transform(visual.find("origin")),
            )
        )
        rows.append(
            dict(
                original_urdf_collision_equals_visual=bool(old_same),
                name=name,
                file=str(path.relative_to(UP)),
                sha256=digest(path),
                marker=marker,
                pose=world(name, set()).tolist(),
                rgb=list(map(float, color.get("rgba").split()[:3]))
                if color is not None
                else [0.7, 0.72, 0.75],
            )
        )
    assert len(rows) == 71 and len(joints) == 70
    return rows, joints


def hulls_for(item):
    source, key, settings = item
    cache = WORK / (key + ".npz")
    if cache.exists():
        return
    m = mesh_at(source)
    m.update_faces(m.nondegenerate_faces() & m.unique_faces())
    m.remove_unreferenced_vertices()
    hulls = m.convex_decomposition(**settings)
    clean = []
    for h in hulls:
        if len(h.vertices) < 4 or np.linalg.matrix_rank(h.vertices - h.centroid) < 3:
            continue
        h = h.convex_hull
        if h.volume > 0:
            assert (
                h.is_watertight and h.is_winding_consistent and len(h.vertices) <= 255
            )
            clean.append(h)
    if not clean:
        raise ValueError("Empty collision body " + str(source))
    arrays = {}
    for i, h in enumerate(clean):
        arrays[f"v{i}"] = h.vertices.astype("f")
        arrays[f"f{i}"] = h.faces.astype("i")
    np.savez_compressed(cache, **arrays)


def usdmesh(stage, path, mesh):
    prim = UsdGeom.Mesh.Define(stage, path)
    pts = mesh.vertices.astype("f")
    prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
    prim.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(len(mesh.faces), 3, dtype="i"))
    )
    prim.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(mesh.faces.astype("i").ravel())
    )
    prim.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.array([pts.min(0), pts.max(0)])))
    prim.CreateSubdivisionSchemeAttr("none")
    return prim


def new_stage(file):
    stage = Usd.Stage.CreateNew(str(file))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, BASE).GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    return stage


def ray_distances(mesh, origin, direction):
    dist = np.full(len(origin), np.nan)
    points, idx, _ = mesh.ray.intersects_location(
        origin, direction, multiple_hits=False
    )
    dist[idx] = np.einsum("ij,ij->i", points - origin[idx], direction[idx])
    return dist


def surface_quality(m, hulls):
    combined = trimesh.util.concatenate(hulls)
    center = m.bounds.mean(0)
    radius = np.linalg.norm(m.extents) * 1.25
    origins = []
    directions = []
    for normal in np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [-1, 1, 1]], float
    ):
        normal /= np.linalg.norm(normal)
        a = np.cross(normal, [0, 0, 1] if abs(normal[2]) < 0.9 else [0, 1, 0])
        a /= np.linalg.norm(a)
        b = np.cross(normal, a)
        proj = (m.vertices - center) @ np.array([a, b]).T
        lo, hi = proj.min(0), proj.max(0)
        x, y = np.mgrid[0.5:34:1, 0.5:34:1] / 34
        plane = (
            center
            + (lo[0] + (hi - lo)[0] * x.ravel())[:, None] * a
            + (lo[1] + (hi - lo)[1] * y.ravel())[:, None] * b
        )
        for sign in (-1, 1):
            origins.extend(plane + sign * radius * normal)
            directions.extend(np.tile(-sign * normal, (len(plane), 1)))
    origin = np.array(origins)
    direction = np.array(directions)
    src = ray_distances(m, origin, direction)
    new = ray_distances(combined, origin, direction)
    a, b = np.isfinite(src), np.isfinite(new)
    common = a & b
    delta = (src[common] - new[common]) * 1000
    return dict(
        rays=len(src),
        source_hits=int(a.sum()),
        proxy_hits=int(b.sum()),
        common=int(common.sum()),
        missing=int((a & ~b).sum()),
        extra=int((b & ~a).sum()),
        abs_mm_p50=float(np.median(abs(delta))),
        abs_mm_p95=float(np.percentile(abs(delta), 95)),
        max_out_mm=float(max(0, delta.max())),
        max_in_mm=float(max(0, -delta.min())),
    )


def old_usd():
    result = {}
    for file in sorted((URDFS / "02_project_derived/isaac_assets").glob("*/*.usda")):
        stage = Usd.Stage.Open(str(file))
        enabled = []
        disabled = []
        bodies = 0
        for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            bodies += int(p.HasAPI(UsdPhysics.RigidBodyAPI))
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            anc = p
            while anc and not anc.HasAPI(UsdPhysics.RigidBodyAPI):
                anc = anc.GetParent()
            if anc:
                group = (
                    enabled
                    if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
                    else disabled
                )
                group.append(anc.GetName())
        result[file.name] = dict(
            rigid_links=bodies,
            enabled_collision_owners=enabled,
            disabled_collision_owners=disabled,
        )
    return result


def build(workers):
    assert (
        subprocess.check_output(
            ["git", "-C", str(UP), "rev-parse", "HEAD"], text=True
        ).strip()
        == PIN
    )
    rows, joints = bodies_and_joints()
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    jobs = {}
    for row in rows:
        if row["marker"] or row["name"] == "base_link":
            continue
        n = row["name"]
        cap = (
            64
            if n.endswith(
                (
                    "hand_base_link",
                    "thumb_link4",
                    "index_link3",
                    "middle_link3",
                    "ring_link3",
                    "little_link3",
                )
            )
            or "hand_" not in n
            else 32
        )
        cfg = dict(
            maxConvexHulls=cap,
            resolution=500000,
            maxNumVerticesPerCH=64,
            minimumVolumePercentErrorAllowed=0.2,
            fillMode="surface",
            asyncACD=False,
        )
        if n in ("L8_Link", "R8_Link"):
            # The flat circular mount has an open central bore. Use sectors from the actual STL.
            cfg = dict(
                maxConvexHulls=24,
                resolution=300000,
                fillMode="surface",
                maxNumVerticesPerCH=64,
                asyncACD=False,
            )
        key = sha256(
            (row["sha256"] + json.dumps(cfg, sort_keys=True)).encode()
        ).hexdigest()
        row["collision_recipe"] = cfg
        row["cache_key"] = key
        jobs[key] = (UP / row["file"], key, cfg)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(hulls_for, jobs.values()))
    print("Decomposed", len(jobs), "distinct source/settings pairs", flush=True)
    visual_stage = new_stage(OUT / "shells.usdc")
    coll_stage = new_stage(OUT / "convex_geometry.usdc")
    detail_stage = new_stage(OUT / "surface_geometry.usdc")
    quality_cache = {}
    vendor = {}
    for f in (URDFS / "01_vendor_original").rglob("*"):
        if f.suffix.lower() == ".stl":
            vendor.setdefault(digest(f), []).append(str(f.relative_to(UP)))
    for r in rows:
        n = r["name"]
        bp = BASE + "/" + n
        m = mesh_at(UP / r["file"])
        r.update(
            triangles=len(m.faces),
            watertight=bool(m.is_watertight),
            winding_consistent=bool(m.is_winding_consistent),
            size_mm=(m.extents * 1000).tolist(),
            vendor_identical=vendor.get(r["sha256"], []),
        )
        x = UsdGeom.Xform.Define(visual_stage, bp)
        x.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(r["pose"]).T.ravel()))
        vis = usdmesh(visual_stage, bp + "/Shell", m)
        vis.CreateDisplayColorAttr([Gf.Vec3f(*r["rgb"])])
        vis.CreateDoubleSidedAttr(True)
        if r["marker"]:
            r["hulls"] = 0
            continue
        # Exact rigid-surface reference. Preserve openings from the trusted shell.
        faces = m.nondegenerate_faces() & m.unique_faces()
        r["removed_degenerate_or_duplicate"] = int(len(m.faces) - faces.sum())
        cleaned = m.copy()
        cleaned.update_faces(faces)
        cleaned.remove_unreferenced_vertices()
        detail_stage.OverridePrim(bp)
        surface = usdmesh(detail_stage, bp + "/Surface", cleaned)

        def triangle_contact(shape):
            shape.CreatePurposeAttr(UsdGeom.Tokens.guide)
            shape.CreateDoubleSidedAttr(True)
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(
                True
            )
            UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr(
                "none"
            )

        triangle_contact(surface)
        coll_stage.OverridePrim(bp)
        if n == "base_link":
            triangle_contact(usdmesh(coll_stage, bp + "/Surface", cleaned))
            r["hulls"] = 0
            r["proxy_kind"] = "fixed_triangle_mesh"
            continue
        r["proxy_kind"] = "convex_compound"

        with np.load(WORK / (r["cache_key"] + ".npz")) as z:
            hs = [
                trimesh.Trimesh(z[f"v{i}"], z[f"f{i}"], process=False)
                for i in range(len(z.files) // 2)
            ]
        for i, h in enumerate(hs):
            shape = usdmesh(coll_stage, bp + f"/Hull_{i:03}", h)
            shape.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(
                True
            )
            UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr(
                "convexHull"
            )
        r["hulls"] = len(hs)
        if r["cache_key"] not in quality_cache:
            quality_cache[r["cache_key"]] = surface_quality(m, hs)
        r["surface_quality"] = quality_cache[r["cache_key"]]
    visual_stage.GetRootLayer().Save()
    coll_stage.GetRootLayer().Save()
    detail_stage.GetRootLayer().Save()
    for name, physics_layer in [
        ("robot_contact.usda", "surface_geometry.usdc"),
        ("robot_convex_candidate.usda", "convex_geometry.usdc"),
    ]:
        composed = new_stage(OUT / name)
        composed.GetRootLayer().subLayerPaths = [physics_layer, "shells.usdc"]
        composed.GetRootLayer().Save()
    report = dict(
        commit=PIN,
        source_urdf=str(MODEL.relative_to(UP)),
        source_urdf_sha256=digest(MODEL),
        source_usd_collision_audit=old_usd(),
        links=rows,
        source_joint_map=joints,
        counts=dict(
            links=len(rows),
            joints=dict(Counter(j["type"] for j in joints.values())),
            mimic=sum(j["mimic"] is not None for j in joints.values()),
            markers=sum(r["marker"] for r in rows),
            hulls=sum(r["hulls"] for r in rows),
            stl_triangles=sum(r["triangles"] for r in rows),
            closed=sum(r["watertight"] for r in rows),
            source_identical_to_vendor=sum(bool(r["vendor_identical"]) for r in rows),
        ),
    )
    (OUT / "inventory.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(report["counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    build(parser.parse_args().workers)
