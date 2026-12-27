"""Partition connected CAD facets, preserving disjoint apertures and thin features."""

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from pxr import UsdPhysics as P, Sdf, Gf


def groups(mesh, pitch, connected=False):
    mesh = mesh.copy()
    mesh.update_faces(mesh.nondegenerate_faces() & mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    face_n = mesh.face_normals
    centers = mesh.triangles_center
    grid = np.floor((centers - mesh.bounds[0]) / pitch).astype(int)
    # Do not join the front and back of a bore or weld unconnected surface islands.
    axes = np.argmax(abs(face_n), axis=1)
    keys = np.column_stack([grid, axes, np.sign(face_n[np.arange(len(axes)), axes])])
    # STL facets include exploded duplicate vertices and CAD internal faces.
    # Group nearby parallel facets; also separate surface layers along the normal.
    # The depth bin prevents a cavity floor from joining its opposite shell.
    layer = np.floor(centers[np.arange(len(axes)), axes] / (pitch * 0.65)).astype(int)
    _, labels = np.unique(np.column_stack([keys, layer]), axis=0, return_inverse=True)
    if connected:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        adj = mesh.face_adjacency
        adj = adj[labels[adj[:, 0]] == labels[adj[:, 1]]]
        graph = coo_matrix(
            (np.ones(len(adj)), (adj[:, 0], adj[:, 1])),
            shape=(len(labels), len(labels)),
        ).tocsr()
        _, labels = connected_components(graph, directed=False)
    order = np.argsort(labels)
    for ids in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        verts = mesh.vertices[np.unique(mesh.faces[ids])]
        norm = np.average(face_n[ids], axis=0, weights=mesh.area_faces[ids])
        norm /= np.linalg.norm(norm)
        yield verts, norm


def author(
    s,
    path,
    mesh,
    material,
    pitch,
    writer,
    collider,
    depth=0.00012,
    connected=False,
    label="Cell",
):
    count = 0
    for v, n in groups(mesh, pitch, connected=connected):
        cloud = np.vstack((v, v - depth * n))
        c = cloud.mean(0)
        scale = max(float(np.ptp(cloud, axis=0).max()), 0.0001)
        points = (cloud - c) / scale
        if np.linalg.matrix_rank(points, tol=1.0e-6) < 3:
            continue
        hull = ConvexHull(points)
        faces = hull.simplices.copy()
        normals = np.cross(
            points[faces[:, 1]] - points[faces[:, 0]],
            points[faces[:, 2]] - points[faces[:, 0]],
        )
        reverse = (normals * hull.equations[:, :3]).sum(1) < 0
        faces[reverse] = faces[reverse, ::-1]
        geo = trimesh.Trimesh(vertices=points, faces=faces, process=False)
        geo.remove_unreferenced_vertices()
        shape = writer(s, f"{path}/{label}{count:05d}", geo)
        shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
        shape.AddScaleOp().Set(Gf.Vec3f(scale))
        shape.CreatePurposeAttr("guide")
        p = shape.GetPrim()
        collider(p, material)
        P.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
        p.AddAppliedSchema("PhysxConvexHullCollisionAPI")
        p.CreateAttribute(
            "physxConvexHullCollision:minThickness", Sdf.ValueTypeNames.Float
        ).Set(0.00001)
        p.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int
        ).Set(255)
        count += 1
    return count
