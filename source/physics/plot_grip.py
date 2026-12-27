"""Plot the measured diametral deformation for the 480 Hz compression fixture."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

OUT = Path(__file__).resolve().parent / "results/elasticity"
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
report = json.loads((OUT / "grip_cpu_480hz.json").read_text())
if not report["pass_all"]:
    raise ValueError("Fixture validation failed")
samples = [item for item in report["samples"] if item["mode"] == "moving_surface"]
trace = np.load(OUT / "grip_cpu_480hz.npz")["trace"][:, ::2]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={"width_ratios": [1, 1.38]})
fig.subplots_adjust(left=0.08, right=0.974, top=0.82, bottom=0.22, wspace=0.30)
colors = ["#748259", "#256855", "#7d8448", "#b06b33", "#ad6073", "#a53c34", "#7c252e"]
labels = ["未熟", "绿熟", "破色", "转色", "粉红", "红熟", "深红"]
ax = axes[0]
measured = [s["reference"]["surface_compression_mm"] for s in samples]
for i, (v, c) in enumerate(zip(measured, colors)):
    ax.barh(i, v, height=0.60, color=c)
    ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=9, color="#26352e")
ax.set(yticks=range(7), xlim=(0, 0.73))
ax.set_yticklabels(labels, fontproperties=font)
ax.invert_yaxis()
ax.set_xlabel("果体两侧总压缩量（mm）", fontproperties=font)
ax.set_title("各成熟度在 2.45 N 下的稳态压缩", loc="left", fontproperties=font, fontsize=13)
ax.grid(axis="x", alpha=0.16)
ax = axes[1]
for i in [1, 4, 5]:
    ax.plot(trace[:, i, 0], trace[:, i, 5], label=labels[i], color=colors[i], lw=2.5)
ax.set_title("同一对夹指加载、保持和松开", loc="left", fontproperties=font, fontsize=13)
ax.set(xlim=(0, 2), ylim=(-0.03, 1.28))
ax.set_xlabel("仿真时间（s）", fontproperties=font)
ax.set_ylabel("果体两侧总压缩量（mm）", fontproperties=font)
ax.text(0.76, 1.21, "2.45 N", ha="center", fontsize=9)
ax.text(1.37, 1.21, "5.0 N", ha="center", fontsize=9)
ax.axvspan(0.45, 0.90, color="#6e796d", alpha=0.08)
ax.axvspan(1.19, 1.50, color="#6e796d", alpha=0.08)
ax.legend(prop=font, loc="upper left", frameon=False)
ax.grid(axis="y", alpha=0.16)
for a in axes:
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
fig.text(
    0.035, 0.94, "番茄抓取柔性   |   Isaac Lab 双平板对照", fontproperties=font, fontsize=19, color="#18352b"
)
fig.text(
    0.038,
    0.055,
    "70 mm 等尺寸试件  ·  480 Hz  ·  从两侧运动面片读取压缩量  ·  文献标定点见 Ince 等（2016），图 6",
    fontproperties=font,
    fontsize=10,
    color="#41564c",
)
fig.savefig(OUT / "grip_force_displacement.png", dpi=160, facecolor="white")
