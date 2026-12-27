"""Separate opposed preload, net contact, and force outside the measured tomato range."""

import csv
import json
import numpy as np


def analyze(path):
    summary = json.loads(path.read_text())
    hz = summary["hz"]
    steps = summary["steps"]
    tag = path.stem
    components = np.zeros((steps, 4))
    tangent_vectors = np.zeros((steps, 3))
    per_link = {}
    with path.with_name(tag + "_contacts.csv").open() as f:
        for r in csv.DictReader(f):
            if r["organ"] != summary["target"]:
                continue
            i = int(r["step"])
            n = r["link"]
            force = float(r["normal_N"])
            components[i] += np.array(
                [force, float(r["Fx"]), float(r["Fy"]), float(r["Fz"])]
            )
            tangent_vectors[i] += [
                float(r.get("tangent_F" + axis, 0.0)) for axis in "xyz"
            ]
            if n not in per_link:
                per_link[n] = np.zeros(steps)
            per_link[n][i] += force
    a = components[:, 0]
    net = np.linalg.norm(components[:, 1:], axis=1)
    normal_resultant = np.linalg.norm(components[:, 1:] - tangent_vectors, axis=1)
    r = dict(
        peak_summed_normal_N=float(a.max()),
        peak_net_reported_contact_N=float(net.max()),
        max_equal_opposed_load_proxy_N=float(np.max((a - normal_resultant) / 2)),
        links={},
    )
    for n, p in per_link.items():
        r["links"][n] = dict(
            peak_projected_normal_N=float(p.max()),
            seconds_above_20N=float(np.sum(p > 20) / hz),
            normal_impulse_Ns=float(p.sum() / hz),
        )
    return r


def organ_peaks(path):
    """Include off-target tomato and non-fruit contacts in the field audit."""
    s = json.loads(path.read_text())
    groups = {"target": {}, "other_fruit": {}, "stem_branch_leaf": {}}
    with path.with_name(path.stem + "_contacts.csv").open() as src:
        for r in csv.DictReader(src):
            name = r["organ"]
            group = (
                "target"
                if name == s["target"]
                else "other_fruit"
                if name.startswith("F_")
                else "stem_branch_leaf"
            )
            pressure = float(r["normal_N"])
            if pressure > groups[group].get("peak_N", -1.0):
                groups[group] = dict(
                    peak_N=pressure, link=r["link"], organ=name, step=int(r["step"])
                )
    return groups
