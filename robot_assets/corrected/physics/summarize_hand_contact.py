"""Summarize actual PhysX load-cell outputs, keeping surface and platen conditions separate."""

from collections import Counter
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parent / "results/hand_contact"
d = json.loads((OUT / "contact_960hz.json").read_text())
repeat = json.loads((OUT / "contact_480hz.json").read_text())
cmp = d["compression"]
friction = d["friction"]
assert len(cmp) == len(repeat["compression"]) and all("pad_shape" in r for r in cmp)
flat = [r for r in cmp if r["pad_shape"] == "platen"]
tips = [r for r in cmp if r["pad_shape"] == "round_16mm"]
loads = [2.45, 10, 20]


def residual(r, f):
    a = r[f"at_{f:g}N"]["closure_mm"]
    projected = np.interp(f, [2.45, 20], [2.45 / r["k2p45"], 20 / r["k20"]])
    return abs(a / projected - 1)


def dist(values):
    return dict(
        zip(
            ("min", "median", "p90", "max"),
            np.percentile(values, [0, 50, 90, 100]).tolist(),
        )
    )


compression = {str(f): dist([residual(r, f) for r in flat]) for f in loads}
agreement = {
    str(f): dist(
        [
            abs(a[f"at_{f:g}N"]["closure_mm"] - b[f"at_{f:g}N"]["closure_mm"])
            for a, b in zip(cmp, repeat["compression"])
        ]
    )
    for f in loads
}


def friction_error(field, target):
    assert all(r[field] is not None and r["sliding_samples"] > 0 for r in friction)
    return dist([abs(r[field] / r[target] - 1) for r in friction])


def middle(stage, rows):
    ids = Counter(r["id"] for r in rows if r["stage"] == stage)
    chosen = ids.most_common(1)[0][0]
    return [r for r in rows if r["id"] == chosen]


summary = dict(
    fruits_tested=len(set(r["id"] for r in cmp)),
    platen_cases=len(flat),
    tip_cases=len(tips),
    friction_cases=len(friction),
    platen_abs_relative_error=compression,
    step_repeat_abs_diff_mm=agreement,
    friction_static_abs_relative_error=friction_error("onset_ratio", "assigned_static"),
    friction_kinetic_abs_relative_error=friction_error(
        "sliding_ratio", "assigned_kinetic"
    ),
    reference_red=[
        (r["angle_deg"], r["pitch_deg"], r["at_20N"]["closure_mm"])
        for r in middle("Red", flat)
    ],
    red_axial_mm=dist(
        [
            r["at_20N"]["closure_mm"]
            for r in flat
            if r["stage"] == "Red" and r["site"] != "Station" and r["angle_deg"] == 0
        ]
    ),
)
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = font.get_name()
plt.rcParams["axes.spines.top"] = plt.rcParams["axes.spines.right"] = False
fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.4, 3.7), layout="constrained")
for stage, label, color in [
    ("Mature green", "绿熟", "#467951"),
    ("Pink", "粉红", "#af5e7d"),
    ("Red", "红熟", "#be4c32"),
]:
    rows = middle(stage, flat)
    vals = np.array(
        [[0] + [r[f"at_{f:g}N"]["closure_mm"] for f in loads] for r in rows]
    )
    x = [0, *loads]
    ax.fill_between(x, vals.min(0), vals.max(0), alpha=0.16, color=color)
    ax.plot(x, np.median(vals, axis=0), ".-", color=color, label=label)
ax.set(
    title="每档取一颗果实，沿八个方向对压",
    xlabel="每侧平板载荷 (N)",
    ylabel="两侧总压缩 (mm)",
    xticks=[0, 2.45, 10, 20],
)
ax.legend(frameon=False)
ax.grid(alpha=0.16)
for substrate, marker, label in [
    ("SmoothRubber", "s", "普通橡胶"),
    ("DragonSkin30", "o", "Dragon Skin 30"),
]:
    rows = [r for r in friction if r["substrate"] == substrate]
    for field, target, c, kind in [
        ("onset_ratio", "assigned_static", "#975334", "起滑"),
        ("sliding_ratio", "assigned_kinetic", "#2e697e", "稳定滑动"),
    ]:
        bx.scatter(
            [r[target] for r in rows],
            [r[field] for r in rows],
            s=35,
            marker=marker,
            edgecolors=c,
            facecolors="none",
            label=label + " · " + kind,
        )
bx.plot([0, 1.85], [0, 1.85], color="#737373", ls=":", lw=1)
bx.set(
    xlim=(0, 1.85),
    ylim=(0, 1.85),
    xlabel="材料对赋值",
    ylabel="台架实测切向力 / 法向力",
    title="两种指腹材料的摩擦",
)
bx.grid(alpha=0.16)
bx.legend(frameon=False, fontsize=8)
fig.savefig(OUT / "hand_contact.png", dpi=175)
print(json.dumps(summary, ensure_ascii=False))
