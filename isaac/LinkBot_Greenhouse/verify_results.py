"""Verify stored native runs, command limits and force traces; retain unsuccessful harvest outcomes."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "robot"))
from removal import assess
from loads import analyze, organ_peaks


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def field_trial(directory, hz, asset, contact):
    path = directory / f"crop{hz}.json"
    info = json.loads(path.read_text())
    assert (
        info["asset_sha256"] == asset and info["greenhouse_contact_sha256"] == contact
    )
    assert set(info["substrate_materials"]) == {
        "SealedConcrete",
        "CompactedSoil",
        "Coir",
        "SheetMetal",
    }
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as trace:
        q, want, command = trace["q"], trace["requested_command"], trace["full_command"]
        limits = trace["dof_limits"]
        assert want.shape == command.shape == (info["steps"], 66)
        assert (
            info["steps"] == round(hz * 5.8)
            and np.isfinite(q).all()
            and np.isfinite(want).all()
        )
        assert np.array_equal(command, np.clip(want, limits[:, 0], limits[:, 1]))
        excess = np.maximum(np.maximum(want - limits[:, 1], limits[:, 0] - want), 0)
        field = {}
        for slot, name in enumerate(trace["names"]):
            hit = excess[:, slot] > 1e-6
            if hit.any():
                field[str(name)] = dict(
                    clamped_steps=int(hit.sum()),
                    max_requested_excess=float(excess[:, slot].max()),
                )
        demand = (
            trace["stiffnesses"] * (trace["command"] - q)
            - trace["dampings"] * trace["qdot"]
        )
        native = trace["projected_joint_reaction"]
        assert np.isfinite(native).all() and np.isfinite(demand).all()
        r2 = list(trace["names"]).index("R2_Joint")
        servo = dict(
            peak_projected_native_reaction_Nm=float(np.abs(native[:, r2]).max()),
            peak_capped_PD_estimate_Nm=float(
                np.abs(
                    np.clip(
                        demand[:, r2], -trace["max_forces"][r2], trace["max_forces"][r2]
                    )
                ).max()
            ),
        )
        q_violation = np.maximum(np.maximum(q - limits[:, 1], limits[:, 0] - q), 0)
        rotation = np.array(
            [not str(n).endswith("_compliance") for n in trace["names"]]
        )
        violations = dict(
            max_rotary_pose_excess_rad=float(q_violation[:, rotation].max()),
            max_pad_pose_excess_m=float(q_violation[:, ~rotation].max()),
        )
    count = 0
    impulse = {"pad": 0.0, "housing": 0.0}
    tangent = 0.0
    with path.with_name(path.stem + "_contacts.csv").open() as source:
        for row in csv.DictReader(source):
            count += 1
            if row["organ"] == info["target"] and row["link"].startswith("right_hand"):
                impulse["pad" if row["link"].endswith("_pad") else "housing"] += (
                    float(row["normal_N"]) / hz
                )
                tangent += float(row["tangent_N"]) / hz
    assert count == info["contact_rows"]
    return dict(
        hz=hz,
        steps=info["steps"],
        target=info["id"],
        detached_at_s=info["detached_at_s"],
        fractures=info["fractures"],
        ground=info["ground_contact_intervals"],
        withdrawal=assess(path),
        hand_loads=analyze(path),
        organ_peaks=organ_peaks(path),
        hand_target_normal_impulses_Ns=impulse,
        sum_hand_target_tangent_magnitudes_Ns=tangent,
        summed_anchor_moment_norms_Nms=info["target_friction_moment_impulse_Nms"],
        native_limit_write_violations=int(
            ((command < limits[:, 0]) | (command > limits[:, 1])).sum()
        ),
        clamped_by_axis=field,
        sampled_physical_limits=violations,
        r2_60Hz=servo,
        steps_per_wall_second=info["physics_steps_s"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    root = args.results

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    summary = {}
    pop = read("population")
    assert (pop["plants"], pop["fruits"], pop["patches"]) == (132, 2992, 77792)
    assert (
        pop["max_mass_error_kg"] < 1e-6
        and pop["max_sector_stiffness_relative_error"] < 1e-6
        and pop["max_dry_pair_error"] < 1e-6
    )
    assert (
        sum(1 for _ in csv.DictReader((root / "fruit_parameters.csv").open())) == 2992
    )
    summary["population"] = pop
    for name in ("regression", "regression_wet_plain"):
        checks = read(name)
        for ep in checks["episodes"]:
            assert (
                ep["plant_fruits"] == 27
                and ep["actors"] == 782
                and ep["max_pose_error"] < 2e-5
                and ep["max_velocity_error"] < 2e-5
            )
        assert checks["joint_friction"]["nonzero_counts"] == [56] * 3
    for ep in read("whole_reset"):
        assert (
            ep["triggered"] == 132
            and ep["station_fruits"] == 36
            and ep["station_sectors"] == 936
            and ep["checked_canopy_bodies"] == 87437
            and ep["checked_native_bodies"] == 88409
            and ep["active_after_reset"] == 2992
            and ep["max_pose_error"] < 2e-5
            and ep["max_velocity_error"] < 2e-5
        )
    summary["whole_reset"] = read("whole_reset")
    assert (
        read("control_rate")["attached_equal"]
        and max(read("control_rate")["max_errors"].values()) == 0
    )
    cases = list(read("sliding").values())
    summary["max_sliding_momentum_residual_Ns"] = max(
        abs(i["reported_Ns"] - i["momentum_Ns"]) for i in cases
    )
    assert summary["max_sliding_momentum_residual_Ns"] < 1e-5
    for i in cases:
        assert abs(i["Mz_Nms"] - i["predicted_Mz_Nms"]) < 1e-6
    for i in read("recontact").values():
        assert i["filtered_impulse_Ns"] == 0 and i["recontact_impulse_Ns"] > 0
    assert read("spin")["pad"] < read("spin")["point"]
    reads = [read("stem" + name) for name in ("_0.5", "", "_2")]
    summary["passed_stems"] = sum(
        sum(bool(r["passed"]) for r in s["specimens"]) for s in reads
    )
    assert (
        all(s["pass_all"] and s["total"] == 56 for s in reads)
        and summary["passed_stems"] == 168
    )
    direction = read("stem_direction")
    summary["max_axial_error_N"] = max(
        abs(x["reported_tension_N"] - max(0, x["axial_command_N"]))
        for x in direction.values()
    )
    assert len(direction) == 12 and summary["max_axial_error_N"] < 0.1
    plates = read("plates/contact_960hz")
    flat = [r for r in plates["compression"] if r["pad_shape"] == "platen"]
    assert (
        len(flat) == 72
        and len(plates["compression"]) == 86
        and len(plates["friction"]) == 12
    )
    force_errors = {}
    for f in (2.45, 10.0, 20.0):
        errors = []
        for r in flat:
            observed = r[f"at_{f:g}N"]
            expected = np.interp(f, [2.45, 20.0], [2.45 / r["k2p45"], 20.0 / r["k20"]])
            assert np.isfinite(observed["closure_mm"]) and observed["closure_mm"] > 0
            errors.append(abs(observed["closure_mm"] / expected - 1.0))
        force_errors[f"{f:g}N"] = dict(
            zip(
                ("median", "p90", "max"),
                map(float, np.quantile(errors, (0.5, 0.9, 1.0))),
            )
        )
    summary["flat_plate_closure_relative_errors"] = force_errors
    fine = [
        r
        for r in read("plates/contact_1920hz")["compression"]
        if r["pad_shape"] == "platen"
    ]

    def case_ids(rows):
        return [(r["id"], r["angle_deg"], r["pitch_deg"], r["pad_shape"]) for r in rows]

    assert case_ids(flat) == case_ids(fine)
    relative = {}
    for f in (2.45, 10.0, 20.0):
        k = f"at_{f:g}N"
        changes = [
            abs(a[k]["closure_mm"] / b[k]["closure_mm"] - 1) for a, b in zip(flat, fine)
        ]
        relative[f"{f:g}N"] = dict(
            zip(
                ("median", "p90", "max"),
                map(float, np.quantile(changes, (0.5, 0.9, 1.0))),
            )
        )
    summary["flat_plate_step_size_change_960_vs_1920"] = relative
    assert relative["20N"]["max"] < 0.05
    assert all(
        np.isfinite([r["onset_ratio"], r["sliding_ratio"]]).all()
        for r in plates["friction"]
    )
    summary["friction_coupon_max_abs_error"] = dict(
        static=max(
            abs(r["onset_ratio"] - r["assigned_static"]) for r in plates["friction"]
        ),
        kinetic=max(
            abs(r["sliding_ratio"] - r["assigned_kinetic"]) for r in plates["friction"]
        ),
    )
    for r in read("tissue").values():
        assert 0 < r["dwell_N"] < r["initial_N"] and r["released_N"] < 0.02
    a, b = read("pinch960"), read("pinch1920")
    for r in a + b:
        assert all(r["projected_normal_within_15pct"]) and all(r["spring_within_15pct"])
    ratios = [
        abs(x["carriage_closure_mm"] / y["carriage_closure_mm"] - 1)
        for i, j in zip(a, b)
        for x, y in zip(i["plateaus"], j["plateaus"])
        if x["applied_N"] in (2.45, 10, 20)
    ]
    assert len(ratios) == 9
    summary["max_loaded_closure_relative_change_960_vs_1920"] = max(ratios)
    assert max(ratios) < 0.05
    assert all(x["passed"] for x in read("floor/drop"))
    for r in read("drop_fruit").values():
        assert (
            0.38 < r["first_contact_s"] < 0.49
            and r["final_quarter_second_z_range_m"] < 0.008
        )
    for r in read("mast")["axes"].values():
        assert abs(r["tip_motion_mm"] / r["beam_prediction_mm"] - 1) < 0.07
    stop = read("stop_load")
    assert (
        stop["clamped"]["independent_stop_Nm"] < 1.2
        and stop["unclamped"]["independent_stop_Nm"] > 45
    )
    bench = read("bench960")
    assert sum(v["both_directions"] for v in bench["motion"].values()) == 46
    assert abs(sum(bench["after_reset"]["masses"]) - 70) < 1e-4
    assert max(bench["mimic_max_rad"].values()) < 0.001
    servos = read("servo960")
    assert len(servos) == 4 and all(
        abs(i["max_drive_estimate_Nm"]) <= i["limit_Nm"] + 1e-6 for i in servos
    )
    backdrive = read("backdrive")
    for row in backdrive.values():
        assert abs(row["static"]["v1"]) < 1e-6 and row["breakaway"]["v1"] > 1e-5
        for test in ("slow", "fast", "reverse"):
            assert np.isclose(
                row[test]["resistance_Nm"],
                row[test]["expected_sliding_Nm"],
                rtol=0.04,
                atol=0.00003,
            )
    for report in read("dependencies").values():
        assert not (report["outside"] or report["missing"] or report["unresolved"])
    support = read("support")
    assert (
        abs(support["mass_kg"] - 70) < 1e-5
        and abs(support["observed_cop_shift_m"] - support["expected_rigid_shift_m"])
        < 0.002
    )
    whole = read("whole")
    assert whole["plants"] == 132 and whole["fruit"] == 2992 and whole["released"] == 0
    assert whole["station_fruits"] == 36 and whole["station_history_sectors"] == 936
    robot = digest(HERE / "robot/LinkBot_Tomato.usdc")
    contact = digest(HERE / "physics/scenes/harvest_contact.usdc")
    summary["fields"] = {
        d: field_trial(root / "field" / d, int(d.split("_")[0]), robot, contact)
        for d in ("480", "960", "1920", "960_repeat")
    }
    with (
        np.load(root / "field/960/crop960.npz") as a,
        np.load(root / "field/960_repeat/crop960.npz") as b,
    ):
        summary["repeat_960_max_absolute_difference"] = {
            k: float(np.max(np.abs(a[k] - b[k])))
            for k in ("q", "Fruit", "full_command")
        }
    (root / "acceptance.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Verified native fixtures, all fruit assignments, four full runs and all joint commands."
    )


if __name__ == "__main__":
    main()
