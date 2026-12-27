from pathlib import Path
import json
import numpy as np
import trimesh
from build import mesh_at, UP, ROWS

D = Path(__file__).resolve().parent


def first(mesh, origins, normal, r):
    t = np.zeros(len(origins))
    for _ in range(180):
        gap = (
            trimesh.proximity.closest_point(mesh, origins - t[:, None] * normal)[1] - r
        )
        if np.max(np.maximum(gap, 0)) < 3.0e-7:
            break
        t += np.maximum(gap, 0)
    return t


def run():
    out = {}
    for n, p in json.loads((D / "parameters.json").read_text())["pads"].items():
        m = mesh_at(UP / ROWS[n]["file"])
        cv = m.convex_hull
        norm, w, l = (np.array(p[k]) for k in ["normal", "width", "length"])
        axes = np.array([w, l, norm])
        pts = m.vertices @ axes.T
        lo = pts.min(0)
        hi = pts.max(0)
        u, v = np.meshgrid(np.linspace(0.25, 0.75, 9), np.linspace(0.5, 0.85, 9))
        xy = np.array(
            [lo[0] + u.ravel() * (hi[0] - lo[0]), lo[1] + v.ravel() * (hi[1] - lo[1])]
        ).T
        row = {}
        for r in (0.0015, 0.008, 0.02, 0.035):
            origins = np.column_stack([xy, np.full(len(xy), hi[2] + r + 0.015)]) @ axes
            e = 1000 * np.abs(first(m, origins, norm, r) - first(cv, origins, norm, r))
            row[str(r)] = dict(
                n=len(e), p95_mm=float(np.quantile(e, 0.95)), max_mm=float(max(e))
            )
        out[n] = row
    (D / "results/finite/probes.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
