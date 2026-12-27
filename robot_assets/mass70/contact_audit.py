"""Reconcile target contact impulses and commanded joint angles in four archived crop trials."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "dynamic" / "results"


def trace_summary(path, limits):
    run = json.loads(path.read_text())
    hz = run["hz"]
    csv_path = path.with_name(path.stem + "_contacts.csv")
    normals = defaultdict(float)
    target_rows = 0
    tangent = 0.0
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["organ"] != run["target"]:
                continue
            target_rows += 1
            normals[row["link"]] += float(row["normal_N"]) / hz
            tangent += float(row["tangent_N"]) / hz
    total = sum(normals.values())
    pad = sum(v for k, v in normals.items() if k.endswith("_pad"))
    with np.load(path.with_suffix(".npz")) as a:
        names = list(map(str, a["names"]))
        bounds = np.array([limits[n] for n in names])
        commands = a["full_command"]
        assert commands.shape == (run["steps"], len(names))
        excess = np.maximum(commands - bounds[:, 1], bounds[:, 0] - commands)
        measured = a["q"]
        actual_excess = np.maximum(measured - bounds[:, 1], bounds[:, 0] - measured)
        violating = {}
        for i, n in enumerate(names):
            bad = excess[:, i] > 1e-4
            if bad.any():
                violating[n] = dict(
                    count=int(bad.sum()),
                    max_rad=float(excess[:, i].max()),
                    min_command=float(commands[:, i].min()),
                    max_command=float(commands[:, i].max()),
                    native_range=bounds[i].tolist(),
                    actual_q_range_sampled=[
                        float(measured[:, i].min()),
                        float(measured[:, i].max()),
                    ],
                    peak_sampled_q_limit_excess=max(
                        0, float(actual_excess[:, i].max())
                    ),
                )
    return dict(
        sha256_contacts=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        asset_sha256=run["asset_sha256"],
        target=run["target"],
        hz=hz,
        steps=run["steps"],
        target_rows=target_rows,
        normal_Ns=total,
        tangential_column_Ns=tangent,
        tangent_to_normal=tangent / total,
        pad_fraction=pad / total,
        other_link_fraction=(total - pad) / total,
        normal_by_link_Ns=dict(normals),
        commanded_outside_native_limits=violating,
        count_q_samples=len(measured),
        detached_s=run["detached_at_s"],
        station_contacts=run["ground_contacts"],
    )


def main():
    bench = json.loads((BASE / "finite/bench480.json").read_text())
    bounds = dict(zip(bench["names"], bench["after_reset"]["dof_limits"]))
    paths = {
        "sdk_finite_480": BASE / "finite/crop480.json",
        "sdk_finite_960": BASE / "finite/crop960.json",
        "sdk_tracked_960": BASE / "tracked/crop960.json",
        "estimated70_tracked_960": HERE / "greenhouse/crop960.json",
    }
    out = {name: trace_summary(path, bounds) for name, path in paths.items()}
    (HERE / "hidden_contacts.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
