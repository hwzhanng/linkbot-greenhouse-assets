"""Ray-sampled CAD front/back envelopes with discontinuity-aware subdivision."""

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from pxr import Gf, UsdPhysics as P, Sdf


def add_hull(s, path, pts, writer, material, bind):
    if np.linalg.matrix_rank(pts - pts.mean(0), tol=4.0e-7) < 3:
        return 0
    c = pts.mean(0)
    scale = float(np.ptp(pts, axis=0).max())
    v = (pts - c) / scale
    hull = ConvexHull(v)
    f = hull.simplices.copy()
    ns = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = (ns * hull.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    mesh.remove_unreferenced_vertices()
    geo = writer(s, path, mesh)
    geo.AddTranslateOp().Set(Gf.Vec3d(*map(float, c)))
    geo.AddScaleOp().Set(Gf.Vec3f(scale))
    geo.CreatePurposeAttr("guide")
    p = geo.GetPrim()
    bind(p, material)
    P.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
    p.AddAppliedSchema("PhysxConvexHullCollisionAPI")
    p.CreateAttribute(
        "physxConvexHullCollision:minThickness", Sdf.ValueTypeNames.Float
    ).Set(0.00001)
    return 1


def envelope(s, root, n, mesh, axis, long, normal, hard, pad, writer, bind):
    basis = np.column_stack([axis, long, normal])
    coords = mesh.vertices @ basis
    low, high = coords.min(0), coords.max(0)
    # Quadrisect coarse cells only where visibility or depth is discontinuous.
    nx, ny = 9, 18
    sub = 4
    xs = np.linspace(low[0] - 1.0e-6, high[0] + 1.0e-6, nx * sub + 1)
    ys = np.linspace(low[1] - 1.0e-6, high[1] + 1.0e-6, ny * sub + 1)
    plane = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)
    frontback = []
    for side, sign in [(high[2] + 0.01, -1), (low[2] - 0.01, 1)]:
        origin = (
            np.concatenate(
                (plane, np.full(plane.shape[:2] + (1,), side)), axis=-1
            ).reshape(-1, 3)
            @ basis.T
        )
        pts, idx, _ = mesh.ray.intersects_location(
            origin, np.tile(normal * sign, (len(origin), 1)), multiple_hits=False
        )
        h = np.full(len(origin), np.nan)
        h[idx] = pts @ normal
        frontback.append(h.reshape(plane.shape[:2]))
    hi, lo = frontback
    mid = np.median(coords[:, 2])
    uid = [0]

    def cell(i, j, size):
        ij = [(i, j), (i + size, j), (i + size, j + size), (i, j + size)]
        av = np.array([hi[x] for x in ij])
        bv = np.array([lo[x] for x in ij])
        patch = hi[i : i + size + 1, j : j + size + 1]
        if not np.isfinite(patch).any():
            return
        if size > 1 and (
            not np.isfinite(patch).all()
            or not np.isfinite(bv).all()
            or abs(hi[i + size // 2, j + size // 2] - av.mean()) > 0.00010
            or np.ptp(av) > 0.0025
            or np.ptp(bv) > 0.0035
        ):
            for dx, dy in [
                (0, 0),
                (size // 2, 0),
                (0, size // 2),
                (size // 2, size // 2),
            ]:
                cell(i + dx, j + dy, size // 2)
            return
        ok = np.isfinite(av) & np.isfinite(bv)
        if ok.sum() < 3:
            return
        for ids in [np.flatnonzero(ok)] if ok.sum() == 3 else [[0, 1, 2, 3]]:
            ids = np.asarray(ids)
            xy = np.array([plane[ij[t]] for t in ids])
            a, z = av[ids], bv[ids]
            cut = np.clip(mid, z, a)
            for owner, mat, top, bot in [(n + "_pad", pad, a, cut), (n, hard, cut, z)]:
                if np.max(top - bot) < 0.00001:
                    continue
                xyz = (
                    np.vstack((np.column_stack((xy, top)), np.column_stack((xy, bot))))
                    @ basis.T
                )
                uid[0] += add_hull(
                    s, f"{root}/{owner}/Cell{uid[0]:05d}", xyz, writer, mat, bind
                )

    for i in range(0, nx * sub, sub):
        for j in range(0, ny * sub, sub):
            cell(i, j, sub)
    return mid, uid[0]
