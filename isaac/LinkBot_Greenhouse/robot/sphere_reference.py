"""Continuous unsigned CAD surface distance as an independent sphere-sweep oracle."""

import csv
import os
import json
from pathlib import Path
import numpy as np
import trimesh
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_surfaces import mesh_at, UP

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("LINKBOT_RESULTS", HERE / "results"))


def distances(mesh, points):
    # Vertex proximity gives an upper bound. Every potentially closer triangle's
    # bounding box must intersect the query cube of that radius.
    return trimesh.proximity.closest_point(mesh, points)[1]


def main():
    inp = list(csv.DictReader((OUT / "cooked_geometry.csv").open()))
    pads = json.loads((HERE / "parameters.json").read_text())["pads"]
    rows = {
        x["name"]: x
        for x in json.loads((HERE.parent / "rebuilt/inventory.json").read_text())[
            "links"
        ]
    }
    detail = []
    report = {}
    for n, p in pads.items():
        mesh = mesh_at(UP / rows[n]["file"])
        r = 0.0015
        normal, w, l = (np.array(p[k]) for k in ("normal", "width", "length"))
        selected = [
            v
            for v in inp
            if v["link"] == n
            and v["zone"] == "pad_center"
            and float(v["sphere_m"]) == r
        ]
        u, v = np.array([[float(x["u"]), float(x["v"])] for x in selected]).T
        cs = mesh.vertices @ np.stack([w, l, normal]).T
        lo = cs.min(0)
        high = cs.max(0)
        origin = (
            (lo[0] + u * (high[0] - lo[0]))[:, None] * w
            + (lo[1] + v * (high[1] - lo[1]))[:, None] * l
            + (high[2] + 0.02) * normal
        )
        t = np.zeros(len(u))
        stop = np.zeros(len(u), bool)
        for _ in range(100):
            ids = np.flatnonzero(~stop)
            if not len(ids):
                break
            delta = distances(mesh, origin[ids] - t[ids, None] * normal) - r
            t[ids] += np.maximum(delta, 0)
            stop[ids] = (delta < 2.0e-7) | (t[ids] > high[2] - lo[2] + 0.04)
        proxy = np.array([float(x["proxy_m"]) for x in selected])
        static = np.array([float(x["CAD_m"]) for x in selected])
        good = stop & (proxy >= 0) & (t < high[2] - lo[2] + 0.04)
        diff = (proxy[good] - t[good]) * 1000
        report[n] = dict(
            total=len(t),
            converged=int(good.sum()),
            p95_mm=float(np.percentile(abs(diff), 95)),
            max_mm=float(max(abs(diff))),
            native_triangle_sweep_p95_mm=float(
                np.percentile(abs(static[good] - t[good]) * 1000, 95)
            ),
        )
        detail.extend(
            [n, float(uu), float(vv), float(a), float(z), float(c), bool(valid)]
            for uu, vv, a, z, c, valid in zip(u, v, t, proxy, static, good)
        )
    with (OUT / "sphere_reference.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "finger",
                "u",
                "v",
                "CAD_m",
                "cooked_proxy_m",
                "cooked_triangle_m",
                "accepted",
            ]
        )
        writer.writerows(detail)
    (OUT / "sphere_reference.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
