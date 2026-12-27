"""Fit fruit surfaces from red RGB pixels and calibrated metric depth only."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def detect(rgb, depth, camera, f, site):
    height, width = depth.shape
    y, x = np.indices(depth.shape)
    z = np.where(np.isfinite(depth), depth, 0)
    xyz = np.stack(((x + 0.5 - width / 2) * z / f, -(y + 0.5 - height / 2) * z / f, -z), axis=-1)
    world = xyz @ camera[:3, :3] + camera[3, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    R, G, B = rgb.astype(float).transpose(2, 0, 1)
    mask = (R > 1.40 * G) & (R > 1.35 * B) & (R > 47) & (z > 0.20) & (z < 1.15)
    mask &= (abs(world[:, :, 1] - site[1]) < 0.265) & (abs(world[:, :, 0] - site[0]) < 0.32)
    dx = np.roll(xyz, -2, axis=1) - np.roll(xyz, 2, axis=1)
    dy = np.roll(xyz, -2, axis=0) - np.roll(xyz, 2, axis=0)
    inward = np.cross(dx, dy)
    inward /= np.maximum(np.linalg.norm(inward, axis=2, keepdims=True), 1e-10)
    interior = cv2.erode(mask.astype("uint8"), np.ones((5, 5), np.uint8)).astype(bool)
    interior &= (
        (inward[:, :, 2] < -0.18)
        & (np.linalg.norm(dx, axis=-1) < 0.030)
        & (np.linalg.norm(dy, axis=-1) < 0.030)
    )
    if interior.sum() < 60:
        return []
    pos = xyz[interior][::4]
    normals = inward[interior][::4]
    votes = np.concatenate([pos + normals * r for r in (0.030, 0.038, 0.046, 0.054)])
    cells, num = np.unique(np.round(votes / 0.009).astype(int), axis=0, return_counts=True)
    tree = cKDTree(pos)
    result = []
    for idx in np.argsort(-num)[:360]:
        if num[idx] < 4:
            break
        c = cells[idx] * 0.009
        if any(np.linalg.norm(c - v[0]) < 0.045 for v in result):
            continue
        near = tree.query_ball_point(c, 0.065)
        if len(near) < 25:
            continue
        p = pos[near]
        n = normals[near]
        length = np.linalg.norm(c - p, axis=1)
        cos = np.sum((c - p) * n, axis=1) / np.maximum(length, 0.001)
        good = (cos > 0.82) & (length > 0.022) & (length < 0.065)
        if sum(good) < 24:
            continue
        q = p[good]
        nn = n[good]

        def residual(a):
            diff = q - a[:3]
            dist = np.linalg.norm(diff, axis=1)
            return np.r_[dist - a[3], ((diff + nn * a[3]) * 0.25).ravel()]

        sol = least_squares(
            residual,
            np.r_[c, np.clip(np.median(length[good]), 0.023, 0.068)],
            bounds=(np.r_[c - 0.016, 0.023], np.r_[c + 0.016, 0.068]),
            loss="soft_l1",
            f_scale=0.0025,
        )
        c = sol.x[:3]
        radius = sol.x[3]
        if any(np.linalg.norm(c - v[0]) < max(0.035, 0.9 * radius) for v in result):
            continue
        u = width / 2 - f * c[0] / c[2] - 0.5
        v = height / 2 + f * c[1] / c[2] - 0.5
        pr = f * radius / -c[2]
        disc = (x - u) ** 2 + (y - v) ** 2 < pr**2
        valid = disc & mask & (abs(np.linalg.norm(xyz - c, axis=-1) - radius) < 0.006)
        cover = valid.sum() / max(1, disc.sum())
        # Depth strictly in front of the fitted sphere is independent evidence of occlusion.
        front = -c[2] - radius * np.sqrt(np.clip(1 - ((x - u) ** 2 + (y - v) ** 2) / pr**2, 0, 1))
        occ = np.mean((z[disc] > 0) & (z[disc] < front[disc] - 0.010))
        if cover < 0.29 or disc.sum() < 200:
            continue
        center = c @ camera[:3, :3] + camera[3, :3]
        result.append(
            (
                c,
                dict(
                    center=center.tolist(),
                    radius=float(radius),
                    uv=[float(u), float(v)],
                    radius_px=float(pr),
                    hue=float(np.median(hsv[:, :, 0][valid])),
                    saturation=float(np.median(hsv[:, :, 1][valid])),
                    visible_red=float(cover),
                    foreground_occlusion=float(occ),
                    eye=camera[3, :3].tolist(),
                    score=float(
                        cover + 0.15 * min(occ, 0.4) - 0.25 * abs(center[1] - site[1]) - 0.20 * (-c[2])
                    ),
                ),
            )
        )
    return [r[1] for r in sorted(result, key=lambda v: -v[1]["score"])]


def accessibility(proposal, depth, camera, focal_px):
    """Count observed obstacles swept by the two open fingers, and select a jaw roll."""
    z = depth[::3, ::3]
    y, x = np.indices(z.shape)
    ok = (z > 0.12) & (z < 1.25)
    optical = np.column_stack(
        (
            ((3 * x[ok] + 0.5 - depth.shape[1] / 2) * z[ok] / focal_px),
            -(3 * y[ok] + 0.5 - depth.shape[0] / 2) * z[ok] / focal_px,
            -z[ok],
        )
    )
    delta = optical @ camera[:3, :3] + camera[3, :3] - proposal["center"]
    side = np.subtract(proposal["eye"], proposal["center"])
    side[2] = 0.0
    side /= np.linalg.norm(side)
    tangent = np.cross([0.0, 0.0, 1.0], side)
    forward = delta @ side
    q = delta[(forward > -0.020) & (forward < 0.22)]
    q = q[np.linalg.norm(q, axis=1) > proposal["radius"] + 0.003]
    lateral = q @ tangent
    vertical = q[:, 2]
    cost = []
    for roll in (0.0, -0.55, 0.55, -1.10, 1.10):
        a = np.cos(roll) * lateral + np.sin(roll) * vertical
        b = -np.sin(roll) * lateral + np.cos(roll) * vertical
        hits = (np.abs(abs(a) - (proposal["radius"] + 0.025)) < 0.010) & (abs(b) < 0.026)
        cost.append((int(hits.sum()), abs(roll), roll))
    n, _, roll = min(cost)
    return n, float(roll)


def approach_standoff(proposal, depth, camera, focal_px):
    """Start the open tool in a depth-observed clear pose whenever the near start is occupied."""
    y, x = np.indices(depth[::2, ::2].shape)
    z = depth[::2, ::2]
    ok = (z > 0.10) & (z < 1.35)
    p = np.column_stack(
        (
            (2 * x[ok] + 0.5 - depth.shape[1] / 2) * z[ok] / focal_px,
            -(2 * y[ok] + 0.5 - depth.shape[0] / 2) * z[ok] / focal_px,
            -z[ok],
        )
    )
    delta = p @ camera[:3, :3] + camera[3, :3] - proposal["center"]
    side = np.subtract(proposal["eye"], proposal["center"])
    side[2] = 0
    side /= np.linalg.norm(side)
    lat = delta @ np.cross([0.0, 0.0, 1.0], side)
    roll = proposal.get("roll", 0.0)
    a = lat * np.cos(roll) + delta[:, 2] * np.sin(roll)
    b = -lat * np.sin(roll) + delta[:, 2] * np.cos(roll)
    along = delta @ side
    gap = proposal["radius"] + 0.025
    for distance in (0.30, 0.35, 0.40, 0.45):
        d = along - distance
        face = (abs(d) < 0.025) & (abs(abs(a) - gap) < 0.012) & (abs(b) < 0.034)
        arms = (abs(d - 0.053) < 0.035) & (abs(abs(a) - gap - 0.003) < 0.010) & (abs(b) < 0.016)
        palm = (abs(d - 0.095) < 0.017) & (abs(a) < 0.090) & (abs(b) < 0.018)
        guide = (abs(d - 0.133) < 0.017) & (abs(a) < 0.021) & (abs(b) < 0.020)
        if not np.any(face | arms | palm | guide):
            return distance
    return 0.46
