"""Reconcile camera proposals, target outcomes, contact data and the full-crop material inventory."""

from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
root = HERE / "results/harvest"
organs = json.loads((HERE / "build/canopy_organs.json").read_text())
expected = {k for k, v in organs.items() if v["kind"] == "Fruit"}
reports = sorted(root.glob("verified_R*/report.json"))
sites = set()
activated = set()
recontacts = set()
rows = []
miss = {}
recorder_frames = 0
for file in reports:
    r = json.loads(file.read_text())
    if r.get("finger_drive_reaction") != "equal_opposite_at_wrist" or not r["full_material"]:
        raise ValueError(f"Inconsistent physics in {file}")
    if sites.intersection(r["plants"]):
        raise ValueError(f"Duplicate trial sites in {file}")
    sites.update(r["plants"])
    miss.update(r["miss"])
    with np.load(file.parent / "replay.npz") as replay:
        activated.update(map(str, replay["soft_keys"]))
        if len(replay["times"]) < 120 or not np.isfinite(replay["poses"]).all():
            raise ValueError(f"Incomplete replay in {file}")
        recorder_frames += len(replay["times"])
    recontacts.update(tuple(p) for p in r["confirmed_recontacts"])
    measurements = np.load(file.parent / "measurements.npz")
    for a in r["attempts"]:
        site = a["plant"]
        tr = measurements[site]
        if not np.isfinite(tr).all() or tr[-1, 0] < 4.38:
            raise ValueError(f"Incomplete sensor data for {site}")
        ev = a["detach"]
        if a["success"]:
            outcome = "held_and_withdrawn"
        elif not ev:
            outcome = "remained_attached"
        elif ev["t"] <= 1.01:
            outcome = "detached_before_grip"
        elif a["final_bilateral_contact_fraction"] <= 0.70:
            outcome = "detached_without_sustained_hold"
        elif a["outward_travel_m"] <= 0.075:
            outcome = "insufficient_outward_travel"
        else:
            outcome = "localization_outside_tolerance"
        own = [e for e in r["events"] if e["name"].startswith("AZ_" + site.replace("-", "_") + "_")]
        own_other = [e for e in own if ev is None or e["name"] != ev["name"]]
        rows.append(
            dict(
                plant=site,
                target=a["target"],
                asset_maturity=a["maturity"],
                outcome=outcome,
                held=a["success"],
                foreground_occlusion_fraction=a["detection"]["foreground_occlusion"],
                localization_error_mm=a["localization_error_m"] * 1000,
                outward_mm=a["outward_travel_m"] * 1000,
                final_bilateral_fraction=a["final_bilateral_contact_fraction"],
                neighbor_fruits=len(a["neighbor_fruit"]),
                non_target_detachments=len(own_other),
                pre_approach_detachments=sum(e["t"] < 0 for e in own),
                pure_torsion=bool(ev and ev["mechanism"] == "torsion"),
                peak_left_contact_N=a["peak_pad_forces_N"][0],
                peak_right_contact_N=a["peak_pad_forces_N"][1],
                time_any_pad_target_above_20N_s=float((tr[:, 4:6].max(1) > 20).sum() / r["hz"]),
                replay=str(file.parent.name + "/replay.npz"),
            )
        )
    measurements.close()
if len(sites) != 132 or activated != expected or len(rows) + len(miss) != 132:
    raise ValueError(
        f"Incomplete coverage: {len(sites)} plants, {len(activated)} fruit, {len(rows)} attempts"
    )


def n(predicate):
    return sum(bool(predicate(v)) for v in rows)


typed = Counter(tuple(sorted([organs[a]["kind"], organs[b]["kind"]])) for a, b in recontacts)
summary = dict(
    versions={"isaaclab": "2.3.2", "dynamics_isaac_sim": "5.1", "rtx_isaac_sim": "6.0.1"},
    sites=len(sites),
    views=2 * len(sites),
    missing_proposal=miss,
    attempts=len(rows),
    solver_hz=240,
    panels=len(reports),
    recorded_30hz_batch_frames=recorder_frames,
    unique_on_vine_nonlinear_fruit=len(activated),
    outcomes=dict(Counter(v["outcome"] for v in rows)),
    by_asset_maturity={
        k: dict(
            attempts=n(lambda r: r["asset_maturity"] == k),
            held=n(lambda r: r["asset_maturity"] == k and r["held"]),
        )
        for k in sorted({v["asset_maturity"] for v in rows})
    },
    neighboring_fruit_touched=n(lambda r: r["neighbor_fruits"]),
    other_fruit_detached=sum(v["non_target_detachments"] for v in rows),
    plants_with_other_fruit_detached=n(lambda r: r["non_target_detachments"]),
    pre_approach_detachments=sum(v["pre_approach_detachments"] for v in rows),
    held_without_neighbor_contact_or_collateral_detachment=n(
        lambda r: r["held"] and not r["neighbor_fruits"] and not r["non_target_detachments"]
    ),
    correct_red_held_without_neighbor_contact_or_collateral_detachment=n(
        lambda r: (
            r["held"]
            and r["asset_maturity"] == "Red"
            and not r["neighbor_fruits"]
            and not r["non_target_detachments"]
        )
    ),
    localization_error_mm_median=float(np.median([v["localization_error_mm"] for v in rows])),
    localization_error_mm_p90=float(np.percentile([v["localization_error_mm"] for v in rows], 90)),
    any_pad_exceeded_20N=n(lambda r: r["time_any_pad_target_above_20N_s"] > 0),
    maximum_pad_contact_N=max(max(x["peak_left_contact_N"], x["peak_right_contact_N"]) for x in rows),
    confirmed_unique_recontacts={" / ".join(k): v for k, v in typed.items()},
    scoring="Target detached after approach, bilateral target contact above 0.1 N for more than 70% of last 0.45 s, outward motion above 75 mm, fitted fruit center error below 45 mm. Damage was not scored.",
)
(root / "field_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
with (root / "field_trials.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda x: x["plant"]))
print(json.dumps(summary, ensure_ascii=False, indent=2))

name_map = {
    "held_and_withdrawn": "持果退出",
    "remained_attached": "目标仍在株上",
    "detached_before_grip": "闭爪前目标已断离",
    "detached_without_sustained_hold": "断离后未持续持果",
    "insufficient_outward_travel": "持续接触但退出距离不足",
    "localization_outside_tolerance": "定位误差超过容差",
}
lines = [
    "# 温室采摘实跑记录",
    "",
    "[遮挡果串录像](occluded_cluster_isaac_sim.mp4) · [全棚运行中的两个工位](field_examples_isaac_sim.mp4) · [逐株表](field_trials.csv) · [机器可读汇总](field_summary.json)",
    "",
    "## 132 株的相机采摘",
    "",
    f"六行共 {len(sites)} 株，每株两个 640 × 512 RGB-D 观测，每株尝试一个红色候选。用 Isaac Lab 2.3.2 与 Isaac Sim 5.1 在 CPU PhysX 上以 240 Hz 推进。12 个相邻作业区累计启用 {len(activated):,} 颗唯一在株果的非线性果面。所有作业区保留夹具、器官、果面及接触轨迹。RTX 回放使用 Isaac Sim 6.0.1。",
    "",
    "| 机械结果 | 株数 |",
    "|---|---:|",
    *[f"| {name_map[k]} | {v} |" for k, v in summary["outcomes"].items()],
    "",
    f"目标中心定位误差中位数 {summary['localization_error_mm_median']:.1f} mm，90 分位 {summary['localization_error_mm_p90']:.1f} mm。{summary['neighboring_fruit_touched']} 株有夹具接触邻果。{summary['plants_with_other_fruit_detached']} 株还发生其他果实断离，共 {summary['other_fruit_detached']} 颗。采摘成功条件采用目标离层断开、双指接触、朝过道位移超过 75 mm 和定位误差小于 45 mm。",
    "",
    "| 源资产成熟度 | 相机选中 | 持果退出 |",
    "|---|---:|---:|",
    *[f"| {k} | {v['attempts']} | {v['held']} |" for k, v in summary["by_asset_maturity"].items()],
    "",
    "## 同一遮挡果串的步长对照",
    "",
    "R03-P04/T01.04 的红熟状态由资产标签事后核对。相机拟合与资产中心相差约 3.05 mm，约 22.7% 的拟合投影存在前景遮挡。下表从同一组相机观测出发。所有果面和手指发生真实接触。手指驱动的反力作用于腕部，夹指和目标之间允许相对滑动。",
    "",
    "| 工况 | 起距 cm | 采样 Hz | 断离时轴向力 N | 断离时扭角 ° | 向外位移 mm | 最后双指持果 | 结果 |",
    "|---|---:|---:|---:|---:|---:|---:|---|",
]
for label, tag in (
    ("对中", "measured_close"),
    ("对中", "measured_close_480hz"),
    ("对中", "measured_close_960hz"),
    ("标准进近", "measured_approach"),
    ("标准进近", "measured_480hz"),
    ("标准进近", "measured_960hz"),
    ("低摩擦偏心", "measured_slip"),
):
    record = json.loads((root / tag / "report.json").read_text())
    a = record["attempts"][0]
    ev = a["detach"] or {}
    value = lambda k: f"{ev[k]:.2f}" if k in ev else "—"
    lines.append(
        f"| [{label}]({tag}/report.json) | {a['standoff_m'] * 100:.1f} | {record['hz']} | {value('tension_N')} | {value('relative_twist_deg')} | {a['outward_travel_m'] * 1000:.1f} | {a['final_bilateral_contact_fraction']:.0%} | {'持果退出' if a['success'] else '未持果退出'} |"
    )
lines.extend(
    [
        "",
        "最后双指持果是末段 0.45 s 中，两侧指垫均与目标接触且各自超过 0.1 N 的时间占比。向外位移是果心沿过道方向的投影。落果滚向过道也可能产生较大的数值，成功判定同时要求双指持果。录像的显示时间从进近起点计算。逐株 NPZ 第一列时间以近程进近起点为零，可加上 report.json 中的 approach_prelude_s 换算。",
        "",
        "## 受力校准与动力学覆盖",
        "",
        "[20 N 平板压缩与旋转拉脱对照图](calibration/fruit_and_stem.png) · [七档果面台架](calibration/grip_cpu_480hz.json) · [56 项果柄台架](stem_calibration.json) · [地面落果台架](floor/drop.json) · [全棚独立加载](release/canopy_240hz_cpu_all.json)",
        "",
        f"全棚独立加载在 2 秒重力静置后分两轮施力，2,992 个离层均可断开。相机采摘运行记录了初始分开后再次发生接触的器官对，其中果–果 {summary['confirmed_unique_recontacts'].get('Fruit / Fruit', 0)} 对，果–叶 {summary['confirmed_unique_recontacts'].get('Fruit / Leaf', 0)} 对。分拣台外的两颗散果从 1 m 释放，分别接触混凝土板和土面。",
        "",
        f"{summary['any_pad_exceeded_20N']} 株的指垫对目标至少有一个物理步超过 20 N。指垫读数由单步接触冲量求得，会受步长、接触流形和夹具姿态影响。损伤缺少本棚实测，持果成功率不能换算为商品果无损率。末端使用笛卡尔夹具，尚缺具体机械臂的关节可达性、真机相机噪声和本棚品种验证。文献实测与插值依据见[材料与换算](../../PARAMETERS.md)。",
        "",
    ]
)
(root / "README.md").write_text("\n".join(lines))

elastic = json.loads((HERE / "fruit_elasticity.json").read_text())
joint = json.loads((HERE / "harvest_parameters.json").read_text())
density = json.loads((HERE / "canopy_parameters.json").read_text())["fruit_density_kg_m3"]
values = json.loads((HERE / "build/canopy_physics_values.json").read_text())
station = json.loads((HERE / "build/sorting.json").read_text())["bodies"]
station_mass = json.loads((HERE / "scenes/mass_properties.json").read_text())["sorting"]
original_density = json.loads((HERE / "parameters.json").read_text())["density_kg_m3"]


def material_row(fid, stage, mass):
    return dict(
        id=fid,
        maturity=stage,
        mass_kg=mass,
        estimated_density_kg_m3=density[stage],
        whole_fruit_stiffness_at_2_45N_N_per_mm=elastic["initial_plate_stiffness_N_mm"][stage],
        whole_fruit_stiffness_at_20N_N_per_mm=elastic["high_plate_stiffness_N_mm"][stage],
    )


inventory = []
for key in sorted(expected):
    fruit = organs[key]
    stage = fruit["maturity"]
    ped = values["P_" + key[2:]]
    area = ped["break_force_N"] / 47.085
    row = material_row(fruit["id"], stage, values[key]["mass_kg"])
    row.update(
        plant=fruit["plant"],
        axial_stiffness_N_m=joint["axial_stiffness_N_m"],
        bending_stiffness_Nm_rad=ped["stiffness_Nm_rad"],
        bending_break_Nm=ped["break_torque_Nm"],
        pure_torsion_break_Nm=joint["torsion_limit_Nm"][stage] * area**1.5,
    )
    for angle, force in zip(joint["twist_degree"], joint["tensile_N"]):
        row[f"tensile_branch_at_{angle}deg_N"] = joint["maturity_factor"][stage] * area * force
    inventory.append(row)
for fid, data in station.items():
    stage = data["maturity"]
    inventory.append(
        material_row(fid, stage, station_mass[fid]["mass_kg"] * density[stage] / original_density)
    )
with (root / "fruit_parameters.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(inventory[0]))
    writer.writeheader()
    writer.writerows(inventory)
