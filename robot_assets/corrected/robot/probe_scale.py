"""Measure cooked fingertip envelope errors at the scale of a probe or a fruit."""

import json
import csv
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
RADII = (0.0015, 0.008, 0.020, 0.035)


def samples(verts, spec, radius):
    width, length, normal = (np.asarray(spec[k]) for k in ("width", "length", "normal"))
    axes = np.stack((width, length, normal))
    points = verts @ axes.T
    lo, hi = points.min(0), points.max(0)
    u, v = np.meshgrid(np.linspace(0.25, 0.75, 9), np.linspace(0.50, 0.85, 9))
    pts = np.stack(
        (
            lo[0] + u.ravel() * (hi[0] - lo[0]),
            lo[1] + v.ravel() * (hi[1] - lo[1]),
            np.full(u.size, hi[2] + radius + 0.015),
        ),
        axis=1,
    )
    return pts @ axes, normal


def run(sim, b):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from omni.physx import get_physx_scene_query_interface

    src = Usd.Stage.Open(b.ASSET)
    probes = {}
    for i, (n, spec) in enumerate(b.D["pads"].items()):
        position = np.array([i * 0.23, 0.0, 0.0])
        cell = "/World/Probe/" + n
        root = UsdGeom.Xform.Define(sim.stage, cell)
        root.AddTranslateOp().Set(Gf.Vec3d(*position))
        for name in (n, n + "_pad"):
            for p in src.GetPrimAtPath("/Robot/" + name).GetChildren():
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    sim.stage.OverridePrim(
                        cell + "/" + name + "_" + p.GetName()
                    ).GetReferences().AddReference(b.ASSET, str(p.GetPath()))
        v = np.asarray(
            UsdGeom.Mesh(src.GetPrimAtPath("/Robot/" + n + "/Shell"))
            .GetPointsAttr()
            .Get()
        )
        for radius in RADII:
            origins, normal = samples(v, spec, radius)
            probes[n, radius] = position, origins, normal
    sim.reset()
    sim.step(render=False)
    q = get_physx_scene_query_interface()
    with (b.OUT / "native_probe.csv").open("w") as file:
        w = csv.writer(file)
        w.writerow(("finger", "radius_m", "x", "y", "z", "travel_m"))
        for (name, radius), (pos, origins, normal) in probes.items():
            for pt in origins:
                hit = q.sweep_sphere_closest(
                    radius, tuple(pos + pt), tuple(-normal), 0.15, bothSides=True
                )
                w.writerow(
                    [name, radius, *pt, hit["distance"] if hit.get("hit") else -1]
                )


def score(out):
    from finite_probe import first
    from build import UP, ROWS, mesh_at

    pads = json.loads((D / "parameters.json").read_text())["pads"]
    with (out / "native_probe.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    stats = {}
    for n, p in pads.items():
        mesh = mesh_at(UP / ROWS[n]["file"])
        stats[n] = {}
        for r in RADII:
            rs = [a for a in rows if a["finger"] == n and float(a["radius_m"]) == r]
            origins = np.array([[float(a[k]) for k in ("x", "y", "z")] for a in rs])
            measured = np.array([float(a["travel_m"]) for a in rs])
            expected = first(mesh, origins, np.array(p["normal"]), r)
            keep = measured >= 0
            e = np.abs((measured - expected)[keep]) * 1e3
            stats[n][str(r)] = dict(
                n=len(keep),
                hits=int(keep.sum()),
                p95_mm=float(np.quantile(e, 0.95)),
                max_mm=float(max(e)),
            )
    (out / "native_probe.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    score(Path(sys.argv[1]))
