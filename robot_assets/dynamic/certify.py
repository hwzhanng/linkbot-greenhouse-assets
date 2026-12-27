"""Reduce the raw acceptance records, retaining the denominators and individual cases."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assembly(records, poses, rigid):
    total = 0.0
    first = np.zeros(3)
    about_origin = np.zeros((3, 3))
    for n, r in records.items():
        mass, center, tensor = (
            r[k]
            for k in (
                ("mass", "com", "inertia") if rigid else ("mass_kg", "com_m", "tensor")
            )
        )
        h = poses[n.removesuffix("_pad")]
        c = h[:3, :3] @ center + h[:3, 3]
        total += mass
        first += mass * c
        about_origin += h[:3, :3] @ tensor @ h[:3, :3].T + mass * (
            np.dot(c, c) * np.eye(3) - np.outer(c, c)
        )
    c = first / total
    return total, c, about_origin - total * (np.dot(c, c) * np.eye(3) - np.outer(c, c))


def evaluate(folder, entry=None):
    params = read(HERE / "parameters.json")
    poses = {
        p["name"]: np.array(p["pose"])
        for p in read(HERE.parent / "rebuilt/inventory.json")["links"]
    }
    b = read(folder / "bench480.json")
    before = assembly(params["physical_parts"], poses, False)
    after = assembly(params["rigid_bodies"], poses, True)
    authored = np.array([params["rigid_bodies"][n]["mass"] for n in b["links"]])
    mass_err = max(abs(authored - b["after_reset"]["masses"]))
    differences = {
        key: float(
            np.max(
                abs(
                    np.array(b["after_reset"][key], dtype=float)
                    - b["in_motion_restored"][key]
                )
            )
        )
        for key in b["after_reset"]
    }
    out = dict(
        config=dict(
            physics="Isaac Sim 5.1 / Isaac Lab 2.3.2, CPU TGS",
            gpu="RTX 5090",
            source=params["source"],
            entry=entry or params["entry"],
            entry_sha256=digest(HERE / (entry or params["entry"])),
        ),
        assembly=dict(
            total_kg=after[0],
            com_m=after[1].tolist(),
            inertia_about_com_kgm2=after[2].tolist(),
            mass_delta_kg=abs(before[0] - after[0]),
            com_delta_m=float(np.linalg.norm(before[1] - after[1])),
            inertia_delta_kgm2=float(np.linalg.norm(before[2] - after[2])),
            max_mass_readback_error_kg=mass_err,
            max_tensor_readback_change=differences,
            hand_kg={
                side: sum(
                    r["mass"]
                    for n, r in params["rigid_bodies"].items()
                    if n.startswith(side + "_hand")
                )
                for side in ("left", "right")
            },
            native=b["authored"],
            dofs=len(b["names"]),
            actuated=len(b["active"]),
            moves_bidirectional=sum(m["both_directions"] for m in b["motion"].values()),
            mimic_max_rad=max(b["mimic_max_rad"].values()),
        ),
    )
    for hz in (480, 960):
        raw = read(folder / f"free{hz}.json")
        static = read(folder / f"balance{hz}.json")
        out[f"load_{hz}"] = dict(
            free=[
                {
                    k: r[k]
                    for k in (
                        "joint",
                        "driver",
                        "torque_Nm",
                        "observed_accel",
                        "predicted_accel",
                    )
                }
                for r in raw
            ],
            max_acceleration_relative=max(
                abs(r["observed_accel"] / r["predicted_accel"] - 1) for r in raw
            ),
            static_spring_max_Nm=max(
                abs(r["observed_Nm"] - r["predicted_Nm"]) for r in static
            ),
            gravity_via_freefall_max_Nm=max(
                abs(r["free_gravity_holding_torque_Nm"] - r["predicted_Nm"])
                for r in static
            ),
            ballast_cases=len(static),
        )
    sc = read(folder / "self_motion.json")
    geo = read(folder / "geometry.json")
    sw = read(folder / "sphere_reference.json")
    out["geometry"] = dict(
        parts=len(geo),
        queries=sum(1 for _ in csv.DictReader((folder / "cooked_geometry.csv").open())),
        pad_center={
            k: r["pad_center_ray"] for k, r in geo.items() if "pad_center_ray" in r
        },
        sweeps=sw,
        largest_body_p95_mm=max((v["whole_ray"]["p95_mm"], k) for k, v in geo.items()),
        endpoint_total=len(sc["endpoint_screens"]),
        endpoint_contacts=sum(bool(r["pairs"]) for r in sc["endpoint_screens"]),
        continuous_contacts=sc["continuous_contacts"],
    )
    for hz in (480, 960):
        r = read(folder / f"material{hz}.json")
        out[f"pad_{hz}"] = dict(
            cases=len(r),
            pass_within_10pct={
                k: sum(abs(a[k] / a["expected_" + k] - 1) <= 0.1 for a in r)
                for k in ("static", "kinetic")
            },
            worst_relative_error={
                k: max(abs(a[k] / a["expected_" + k] - 1) for a in r)
                for k in ("static", "kinetic")
            },
            max_pad_error_mm=max(abs(a["delta_mm"] - a["predicted_mm"]) for a in r),
        )
        out[f"pinch_{hz}"] = read(folder / f"pinch{hz}.json")
        fruit = read(HERE / "results" / f"contact_{hz}hz.json")
        out[f"fruit_{hz}"] = dict(
            compression_cases=len(fruit["compression"]),
            friction_cases=len(fruit["friction"]),
            maturities=sorted({r["stage"] for r in fruit["compression"]}),
            red_platen=next(
                {k: a[k]["closure_mm"] for k in ("at_2.45N", "at_10N", "at_20N")}
                for a in fruit["compression"]
                if a["id"] == "R02-P03/T02.02"
                and a["angle_deg"] == a["pitch_deg"] == 0
                and a["pad_shape"] == "platen"
            ),
        )
        from loads import analyze

        contact_load = analyze(folder / f"crop{hz}.json")
        trial = read(folder / f"crop{hz}.json")
        ctrl = read(folder / f"control{hz}.json")
        with (
            np.load(folder / f"crop{hz}.npz") as a,
            np.load(folder / f"control{hz}.npz") as c,
        ):
            same = np.array_equal(a["full_command"], c["full_command"])
            wrist = a["wrist_wrench"] - c["wrist_wrench"]
            w = np.linalg.norm(wrist[:, :3], axis=1)
            m = np.linalg.norm(wrist[:, 3:], axis=1)
            last_hand = a["poses"][
                -1, list(a["links"]).index("right_hand_base_link"), :3
            ]
        out[f"field_{hz}"] = dict(
            summary=trial,
            target_loads=contact_load,
            commands_identical=bool(same),
            control_rows=ctrl["contact_rows"],
            control_release=ctrl["detached_at_s"],
            wrist_force_difference_peak_N=float(max(w)),
            wrist_moment_difference_peak_Nm=float(max(m)),
            final_fruit_to_wrist_m=float(
                np.linalg.norm(last_hand - trial["last_fruit_xyz"])
            ),
        )
        assert same and ctrl["contact_rows"] == 0 and ctrl["detached_at_s"] is None
        assert trial["asset_sha256"] == out["config"]["entry_sha256"]
    out["whole"] = read(folder / "whole.json")
    assert (
        out["whole"]["asset_sha256"]
        == b["asset_sha256"]
        == out["config"]["entry_sha256"]
    )
    (folder / "metrics.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--entry")
    args = p.parse_args()
    evaluate(args.directory.resolve(), args.entry)
