"""Check the native surface comparison directly against source CAD in each link frame."""

import csv
import json
from pathlib import Path
import sys
import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from build_surfaces import mesh_at, UP


def run(folder):
    d = Path(__file__).resolve().parent
    rows = {
        a["name"]: a
        for a in json.loads((d.parent / "rebuilt/inventory.json").read_text())["links"]
    }
    source = list(csv.DictReader((folder / "cooked_geometry.csv").open()))
    out = {}
    summary = []
    for name, meta in rows.items():
        if meta["marker"]:
            continue
        mesh = mesh_at(UP / meta["file"])
        rs = [r for r in source if r["link"] == name and r["zone"] == "whole"]
        origins = []
        dirs = []
        for r in rs:
            k = int(r["basis"].split("_")[-1])
            n, w, l = (np.eye(3)[j % 3] for j in (k, k + 1, k + 2))
            sgn = int(r["sign"])
            low, hi = mesh.bounds
            origin = (
                low + float(r["u"]) * (hi - low) * w + float(r["v"]) * (hi - low) * l
            )
            origin[k] = (hi[k] + 0.02) if sgn > 0 else (low[k] - 0.02)
            origins.append(origin)
            dirs.append(-sgn * n)
        origins = np.array(origins)
        hit, idx, _ = mesh.ray.intersects_location(
            origins, np.array(dirs), multiple_hits=False
        )
        truth = np.full(len(rs), -1.0, dtype=float)
        truth[idx] = np.linalg.norm(hit - origins[idx], axis=1)
        proxy = np.array([float(r["proxy_m"]) for r in rs])
        native = np.array([float(r["CAD_m"]) for r in rs])
        both = (truth >= 0) & (proxy >= 0)
        err = abs(proxy[both] - truth[both]) * 1000
        shape_hit = proxy >= 0
        approx = (
            origins[shape_hit] + np.asarray(dirs)[shape_hit] * proxy[shape_hit, None]
        )
        local = np.full(len(rs), -1.0)
        # Unsigned nearest-shell distance is complementary to axial first-hit error.
        local[shape_hit] = trimesh.proximity.closest_point(mesh, approx)[1] * 1000
        out[name] = dict(
            proxy_to_nearest_CAD_p95_mm=float(np.percentile(local[shape_hit], 95)),
            proxy_to_nearest_CAD_max_mm=float(max(local[shape_hit])),
            total=len(rs),
            both=int(sum(both)),
            true_miss=int(sum((truth >= 0) & (proxy < 0))),
            false_hit=int(sum((truth < 0) & (proxy >= 0))),
            p95_mm=float(np.percentile(err, 95)),
            p99_mm=float(np.percentile(err, 99)),
            max_mm=float(max(err)),
        )
        summary.extend(
            (name, r["basis"], r["sign"], r["u"], r["v"], dist, nd, pd, gap)
            for r, dist, nd, pd, gap in zip(rs, truth, native, proxy, local)
        )
    (folder / "cad_rays.json").write_text(json.dumps(out, indent=2) + "\n")
    with (folder / "cad_rays.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "part",
                "basis",
                "sign",
                "u",
                "v",
                "CAD_m",
                "native_reference_m",
                "dynamic_m",
                "proxy_to_nearest_CAD_mm",
            ]
        )
        writer.writerows(summary)


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
