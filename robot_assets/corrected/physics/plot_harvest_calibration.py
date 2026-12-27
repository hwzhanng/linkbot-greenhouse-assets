"""Plot the physical test fixtures against their external calibration points."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
out = here / "results/harvest"
plate = json.loads((out / "calibration/grip_cpu_480hz.json").read_text())
stalk = json.loads((out / "stem_calibration.json").read_text())
elastic = json.loads((here / "fruit_elasticity.json").read_text())
if not (plate["pass_all"] and stalk["pass_all"]):
    raise ValueError("Calibration fixture did not pass")
stages = ["Mature green", "Pink", "Red"]
colors = ["#427663", "#b95c77", "#a24235"]
samples = {a["maturity"]: a for a in plate["samples"] if a["mode"] == "moving_surface"}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), layout="constrained")
for stage, color in zip(stages, colors):
    observed = [samples[stage][s]["closure_mm"] for s in ("reference", "high_load")]
    expected = [
        load / elastic[key][stage]
        for load, key in [(2.45, "initial_plate_stiffness_N_mm"), (20, "high_plate_stiffness_N_mm")]
    ]
    axes[0].plot([2.45, 20], expected, color=color, lw=1.4, alpha=0.65)
    axes[0].scatter([2.45, 20], expected, marker="x", color=color, s=50)
    axes[0].scatter([2.45, 20], observed, facecolor="none", edgecolor=color, s=85, label=stage)
axes[0].set(
    xlim=(0, 22.5),
    ylim=(0, 7.1),
    xticks=[2.45, 20],
    xlabel="Applied plate load (N)",
    ylabel="Diametral jaw closure (mm)",
    title="Whole-fruit compression",
)
axes[0].legend(frameon=False)
tests = sorted(
    [x for x in stalk["specimens"] if x["mode"] == "twist_pull" and x["stage"] == "Red"],
    key=lambda x: x["reference_angle"],
)
ref = [x["reference_angle"] for x in tests]
axes[1].plot(
    ref,
    [x["reference_force_N"] for x in tests],
    color="#717a77",
    lw=1.4,
    marker="x",
    label="Published mean",
)
axes[1].scatter(
    [x["relative_twist_deg"] for x in tests],
    [x["applied_N"] for x in tests],
    facecolor="none",
    edgecolor="#a24235",
    s=70,
    label="Isaac Lab",
)
axes[1].set(
    xlabel="Rotation (degrees)",
    ylabel="Tensile load at release (N)",
    xticks=[0, 90, 180, 270, 360],
    ylim=(7.8, 13.3),
    title="Ripe pedicel under twist and pull",
)
axes[1].legend(frameon=False)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.20)
fig.suptitle("480 Hz physical fixture checks   ·   circles show simulated measurements", fontsize=13)
fig.savefig(out / "calibration/fruit_and_stem.png", dpi=180, facecolor="white")
