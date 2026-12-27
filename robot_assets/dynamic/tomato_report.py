"""Collect evidence for the fruit-sized fingertip and the detailed CAD comparison."""

import json
from pathlib import Path
import numpy as np
from loads import analyze, organ_peaks
from removal import assess

D = Path(__file__).resolve().parent
F = D / "results/finite"
P = D / "results/product"


def read(p):
    return json.loads(p.read_text())


def formats(xs, places=3):
    return " / ".join(f"{x:.{places}f}" for x in xs)


def tab(rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def write():
    m = read(F / "metrics.json")
    mass = m["assembly"]
    w = m["whole"]
    smoke = read(F / "portable_smoke.json")
    sites = [read(F / f"plant_{site}.json") for site in ("R01-P01", "R06-P22")]

    eq = read(D / "fruit_equivalence.json")
    assert eq["fixture_sha256"] == m["config"]["entry_sha256"]
    point = read(F / "native_probe.json")
    geometry = []
    for radius in ("0.0015", "0.008", "0.02", "0.035"):
        rows = [r[radius] for r in point.values()]
        geometry.append(
            [
                1000 * float(radius),
                f"{sum(r['hits'] for r in rows)}/{sum(r['n'] for r in rows)}",
                f"{min(r['p95_mm'] for r in rows):.3f}–{max(r['p95_mm'] for r in rows):.3f}",
                f"{max(r['max_mm'] for r in rows):.3f}",
            ]
        )
    pop = read(F / "fruit_population.json")
    population_rows = []
    for name, row in pop["maturity"].items():
        mass_stats = row["mass_kg"]
        stiff = row["plate_20N_N_mm"]
        population_rows.append(
            [
                name,
                row["n"],
                formats([1000 * mass_stats[k] for k in ("p05", "median", "p95")], 1),
                formats([stiff[k] for k in ("p05", "median", "p95")], 2),
            ]
        )
    press = []
    val = {}
    for hz in (480, 960, 1920):
        data = read(F / f"pinch{hz}.json")
        val[hz] = np.array(
            [
                [x["fruit_closure_rel_to_0p2N_mm"] for x in r["plateaus"][1:4]]
                for r in data
            ]
        )
        for entry, row in zip(data, val[hz]):
            press.append(
                [hz, entry["maturity"], entry["fruit"], *(f"{x:.3f}" for x in row)]
            )
    shifts = []
    for h in (480, 960):
        errors = abs(val[h] / val[h * 2] - 1)
        shifts.append(
            [
                h,
                h * 2,
                int((errors <= 0.05).sum()),
                len(errors.ravel()),
                float(errors.max()),
            ]
        )
    field = []
    all_fields = {}
    for name, hz, label in [
        ("finite", 480, "成品，双指"),
        ("finite", 960, "成品，双指"),
        ("cradle", 960, "成品，加中指和无名指支撑"),
        ("tracked", 960, "成品，加触觉球心估计"),
        ("product", 480, "精细分片对照"),
        ("product", 960, "精细分片对照"),
        ("product", 1920, "精细分片对照"),
        ("guarded", 960, "精细分片，加触觉退回"),
        ("interface", 480, "精细分片，加果面柔顺接触"),
    ]:
        q = D / "results" / name / f"crop{hz}.json"
        if not q.exists():
            early = q.with_name(q.stem + "_divergence.json")
            if early.exists():
                field.append(
                    [
                        label,
                        hz,
                        "中止",
                        "—",
                        "—",
                        "—",
                        f"{read(early)['time']:.3f} s 数值发散",
                    ]
                )
            continue
        rr = read(q)
        loads = analyze(q)
        peak = max(
            (v["peak_projected_normal_N"] for v in loads["links"].values()), default=0.0
        )
        release = rr["detached_at_s"]
        if name in ("finite", "cradle", "tracked"):
            assert rr["asset_sha256"] == eq["fixture_sha256"]
        organ = rr["actor_impulses_Ns"]
        observed = [k for k in organ if k != rr["target"] and k.startswith("F_")]
        row = dict(
            asset_sha256=rr["asset_sha256"],
            single_link_peak_N=peak,
            summed_normal_peak_N=loads["peak_summed_normal_N"],
            net_vector_peak_N=loads["peak_net_reported_contact_N"],
            target_released_s=release,
            organ_fractures=rr["fractures"],
            direct_neighbor_fruits=observed,
            ground_contacts=rr["ground_contacts"],
            restored_initial_pairs=rr["rearmed"],
            force_retreat_at_s=rr.get("force_retreat_at_s"),
        )
        row["whole_workcell_link_organ_peaks"] = organ_peaks(q)
        row["summed_target_normal_impulse_Ns"] = sum(
            v["normal_impulse_Ns"] for v in loads["links"].values()
        )
        row["withdrawal"] = assess(q)
        all_fields[f"{name}/{hz}"] = row
        field.append(
            [
                label,
                hz,
                "在株" if release is None else f"{release:.3f} s",
                f"{peak:,.2f}",
                len(observed),
                len(rr["fractures"]),
                ", ".join(s.split("/")[-1] for s in rr["ground_contacts"]) or "无",
            ]
        )
    main = [all_fields[f"finite/{h}"] for h in (480, 960)]
    within = all(0 < x["single_link_peak_N"] <= 20 for x in main)
    both_attached = all(x["target_released_s"] is None for x in main)
    press_order = all(np.all(np.diff(arr, axis=0) > 0) for arr in val.values())
    static = m["load_960"]
    servo = read(F / "servo480.json")
    friction = []
    for hz in (480, 960):
        r = read(F / f"material{hz}.json")
        windows = [
            sum(
                abs(z["static_window_ms"][str(ms)] / z["expected_static"] - 1) <= 0.1
                for z in r
            )
            for ms in (20, 40, 80)
        ]
        friction.append(
            [
                hz,
                len(r),
                m[f"pad_{hz}"]["pass_within_10pct"]["static"],
                m[f"pad_{hz}"]["pass_within_10pct"]["kinetic"],
                " / ".join(map(str, windows)),
            ]
        )
    ref = read(F / "self_motion.json")
    mech = dict(
        measured_on_hardware=False,
        fixture_and_shipped_SI_equivalent=eq["equal_composed_scene"],
        active_channels=mass["actuated"],
        motion_bidirectional=mass["moves_bidirectional"],
        discrete_ripeness_order_all_loads=bool(press_order),
        calibration_force_ceiling_per_side_N=20.0,
        lateral_both_runs_inside_tested_load_range=bool(within),
        lateral_both_remained_attached=bool(both_attached),
        samples_per_ripeness_pinch=1,
        continuous_pinch_half_step_sensitivity=shifts,
        rate_specific_field=all_fields,
        validated_target_extractions=sum(
            v["single_link_peak_N"] <= 20 and v["withdrawal"]["held_through_withdrawal"]
            for key, v in all_fields.items()
            if key.split("/")[0] in ("finite", "cradle", "tracked")
        ),
    )
    impulses = [v["summed_target_normal_impulse_Ns"] for v in main]
    mech["checks"] = dict(
        SI_stage_and_package=smoke["metre_unit"] == smoke["mass_unit"] == 1.0
        and smoke["up_axis"] == "Z",
        analytical_static_within_0p02_Nm=bool(static["static_spring_max_Nm"] < 0.02),
        all_active_axes_bidirectional=mass["moves_bidirectional"] == 46,
        all_fruit_scale_probe_p95_within_0p25_mm=all(
            row[str(rad)]["hits"] == row[str(rad)]["n"]
            and row[str(rad)]["p95_mm"] <= 0.25
            for row in point.values()
            for rad in (0.020, 0.035)
        ),
        all_radii_p95_within_0p25_mm=all(
            r["p95_mm"] <= 0.25 for row in point.values() for r in row.values()
        ),
        material_static_and_kinetic_within_10_percent=all(
            f[1] == f[2] == f[3] == 32 for f in friction
        ),
        all_pinch_loads_within_5_percent_step_halving=all(
            row[2] == row[3] for row in shifts
        ),
        closed_loop_field_total_impulse_within_5_percent=abs(
            impulses[0] / impulses[1] - 1
        )
        <= 0.05,
        enclosed_harvest_withdrawal_demonstrated=bool(
            mech["validated_target_extractions"]
        ),
        all_132_plants_loaded=w["plants"] == 132 and w["fruit"] == 2992,
    )
    (F / "release_checks.json").write_text(
        json.dumps(mech, indent=2, ensure_ascii=False) + "\n"
    )
    summary = (
        "两次均在台架的 20 N 载荷范围内。"
        if within
        else "至少一个频率的接触超过台架 20 N 证据上限。"
    )
    end = "目标果两次均保持在株。" if both_attached else "断离记录见下表。"
    d = [x["single_link_peak_N"] for x in main]
    tracked = all_fields["tracked/960"]
    fracture = next(iter(tracked["organ_fractures"].values()))
    text = f"""# LinkBot 番茄采摘机器人物理验收

交付资产 [LinkBot_Tomato.usdc](LinkBot_Tomato.usdc) 包含双臂、双手、柔顺指腹、材料和碰撞。可在 Isaac Sim 打开 [standalone.usda](standalone.usda)，或通过 [robot.py](robot.py) 接入 Isaac Lab。验证平台为 Isaac Lab 2.3.2、Isaac Sim 5.1、CPU PhysX TGS。视频在 Isaac Sim 6.0.1 RTX 中逐帧回放实测轨迹。

**验收结论。** 机器人机构和台架已实跑。在半径 20–35 mm 的物体上，成品指腹接触几何达到原定 0.25 mm P95 工程目标。遮挡工位的同一双指动作在 480、960 Hz 下，单连杆对目标果的最大法向力分别为 {formats(d, 2)} N。{summary}{end} 这两次不能建立已稳定采下并带果退出的结论。另一次 960 Hz 触觉辅助试次在 {tracked["target_released_s"]:.3f} s 记录到目标果断离。断前轴向张力 {fracture["tension_N"]:.2f} N，该果当时模型阈值 {fracture["limit_N"]:.2f} N；单连杆对目标果的峰值 {tracked["single_link_peak_N"]:.2f} N。果实滑出，依次碰到排水槽、土面，手空载退出。未经本机称重和匹配的夹压、摩擦与断离试验，目前无法给出真机预测精度。[整棚、工位、断离和对照录像](results/finite/harvest_review.mp4) · [单次断离近景](results/tracked/crop960_rtx.mp4)

| 六项验收 | 实际检查与结果 |
|---|---|
| 1　单位、来源、运行覆盖 | 逐项记录旧值、新值、单位和证据。米、kg、Z 向上。成品 USD 无外部图层依赖，实验源图层和成品在同一 SI 场景组合后，完整内容散列一致。另将成品复制至独立空目录，原生 Sim 直接打开并实际驱动 {smoke["steps"]} 步，右肘对 +0.10 rad 指令运动 {smoke["achieved_delta_rad"]:.3f} rad。[独立打开测试](results/finite/portable_smoke.json) · [物理量变化账本](parameter_changes.csv) · [组成等价性](fruit_equivalence.json) |
| 2　质量、质心与惯量 | 共 {mass["native"]["bodies"]} 个原生刚体。总名义质量 {mass["total_kg"]:.5f} kg，单手各 {mass["hand_kg"]["left"]:.3f} kg。在 3 个姿态分别加载 0、0.5 kg，960 Hz 扭矩对解析值最大绝对差 {static["static_spring_max_Nm"]:.5f} N·m。分件合并与指腹拆分前后，总质心偏差 {mass["com_delta_m"]:.2g} m。|
| 3　关节、传动、驱动 | {mass["dofs"]} 个原生自由度，{mass["moves_bidirectional"]}/46 个主动通道双向运动通过；10 个机械从动轴、10 个指腹压缩自由度。从动关系最大偏差 {mass["mimic_max_rad"]:.6f} rad。两臂和左右手分别加载已知脉冲，最大角加速度相对偏差 {100 * static["max_acceleration_relative"]:.2f}%。另有 {len(servo)} 轴的实际斜坡、反向和饱和时序。自由机构辨识时移除碰撞子树，其余自碰、整棚和采摘运行保留碰撞。|
| 4　外壳与接触 | 原厂外形保留。{m["geometry"]["parts"]} 件实体、{m["geometry"]["queries"]:,} 条原生碰撞查询；{len(ref["endpoint_screens"])} 个限位姿态和连续组合运动。十指端按有限大小物体实测，结果见下表。精细槽与细茎相关的误差单列。|
| 5　果实形变、指腹柔顺与摩擦 | 全果独立台架每个频率 {m["fruit_960"]["compression_cases"]} 种压缩、{m["fruit_960"]["friction_cases"]} 种摩擦工况，覆盖 {len(m["fruit_960"]["maturities"])} 档成熟度。成品拇指、食指又对三颗具名果实测量，夹力和步长见下表。|
| 6　机器人与温室 | 在同一遮挡红熟果完成定位、接近、闭合、扭拉和退出指令。两个步长使用同初始姿态与逐步相同命令做屏蔽接触对照，对照均为 0 次机器人–器官接触、目标保持在株。整棚另实际加载 {w["plants"]} 株、{w["fruit"]:,} 个在株果与台面 36 颗果，共 {w["patches"]:,} 个动态表面片。|

## 接触几何的尺度

逐件对照由供应商外壳三角面独立求最近表面距离，另从 Isaac 原生求解器发出球形探针，记录指腹中央首碰行程。成品将每个末节的背壳与承压指腹各用一个连续凸面表示，使宏观圆果难以陷入离散碰撞片缝隙。代价是填平细凹槽。相同细节 CAD 另存于完整复现包；它在刚板和小探针上精确，原生自由夹持的异常大力已保留。[逐指逐尺度结果](results/finite/native_probe.json) · [失败与精细几何记录](CAD_CONTACT.md)

| 探针半径 mm | 命中数 / 总数 | 各指首碰误差 P95 范围 mm | 最大误差 mm |
|---:|---:|---:|---:|
{tab(geometry)}

20、35 mm 指球仅用于比较接触足印。1.5 mm 探针及零半径射线的实测误差更大。果柄、细叶边缘经过指腹凹槽时，微小接触顺序仍可能改变。两根指头的表面位置误差还会叠加，因此尤其轻的夹力不适合作高精度位移反演。完整源数据附带逐件漏碰、额外碰撞和贯穿孔的深度误差。

## 台架、文献与假设

单手 1.2 kg 来自厂家整手名义值。分配掌部 55%、拇指 13%、其余每指 8% 是内部配重假设。固定指尖标记不承载质量。每个指腹 2 g 已计入总量，一维法向弹簧阻尼采用 12,000 N/m、4 N·s/m、最大压缩 2.5 mm。旧组合手指关节统一的 100 N·m effort 已按关节替换。左侧运动标定来自仓库 G20 记录，迁移至 L20 机构和右侧存在型号与个体差异。连续工作力矩、指皮材质、湿态摩擦及电机时延仍缺少本机测量。[厂家整手规格](https://www.linkerhand.com/details/LinkerHandL20/)

报告中的闭合量以 0.2 N 预载为零，扣除了双指腹法向压缩；2.45、10、20 N 均为每侧施力。七档果实按个体网格尺度、体积、成熟度、密度及果实 ID 决定参数。文献锚点为三档，另四档含插值或外推。双指台架每档取一个固定实例，步长变化属于同一实例重复计算。独立整果平板实验可用于比较边界条件。表中mm表示两端之间的总闭合量。[Jadelo F1 整果压缩研究](https://doi.org/10.3965/j.ijabe.20160906.1999)

| Hz | 成熟度 | 果实 ID | 2.45 N，mm | 10 N，mm | 20 N，mm |
|---:|---|---|---:|---:|---:|
{tab(press)}

连续指标相对更细步长的变化在 5% 内，480→960 Hz 为 {shifts[0][2]}/9，最大变化 {100 * shifts[0][4]:.1f}%；960→1920 Hz 为 {shifts[1][2]}/9，最大变化 {100 * shifts[1][4]:.1f}%。卸载、回弹与残余位移原始时序也归档。组织损伤、瘀伤阈值、局部压力和湿态抓取没有匹配实测标定。

对目标红熟果，Dragon Skin 30 名义有效静/动摩擦为 1.170/0.936，普通光滑橡胶为 0.279/0.220。硅胶研究中十颗果的自重静摩擦范围 1.15–1.79。动摩擦、湿度效应与高载高速外推均带有额外假设。台架比较的是给定材料对与仿真中起滑、稳滑所得的有效系数。表内按相对设定值 10% 工程误差计数。静摩擦由起滑前 40 ms 的加载冲量与实测法向冲量之比求得；20 和 80 ms 为敏感性对照。[Dragon Skin 30 拉滑试验](https://doi.org/10.25165/j.ijabe.20221502.6672) · [普通橡胶试验](https://doi.org/10.1002/fsn3.986)

| Hz | 工况 | 静摩擦通过 | 动摩擦通过 | 20 / 40 / 80 ms 通过数 |
|---:|---:|---:|---:|---|
{tab(friction)}

下表列出 {pop["plants"]} 株上 {pop["fruits"]:,} 颗果实的模型赋值分布，每行按 P5 / 中位数 / P95 排列。质量来自几何和估计密度，刚度是整果平板等效割线值。这里描述温室资产内的变异；这些果实没有独立称重。[逐果 ID、质量、刚度及材料对](results/finite/fruit_individuals.csv)

| 成熟度 | 在株果数 | 质量 g | 20 N 平板割线刚度 N/mm |
|---|---:|---:|---:|
{tab(population_rows)}

## 遮挡工位与失效样例

R02-P03 有 27 颗在株果。使用该工位存档的 Isaac RGB-D、相机内外参及给定像素选定红熟果，球面拟合得到目标中心。前景遮挡约 60.1%，相对场景初始中心偏差约 9.6 mm。动作由逆运动学、关节驱动与指腹接触反馈生成，安装方向使用测绘模型筛选。全程保留接触冲量、果面 26 个面片姿态、果穗、邻果、断离和退出，不使用粘连约束。单连杆法向峰值超过 20 N 的试次超出了压缩标定范围。接触法向力之和、矢量合力和弹簧轴向力可分别核对。[逐步载荷和事件](results/finite/release_checks.json)

| 配置 | Hz | 目标状态或断离时刻 | 单连杆峰值 N | 直接触碰的其他果实数 | 全株断离数 | 目标着地碰撞体 |
|---|---:|---|---:|---:|---:|---|
{tab(field)}

果面负载通过果核、果柄传入果穗；遮挡枝叶可绕其根部让位。初始重叠器官分开后恢复相互碰撞。果柄以拉伸、相对扭角及弯曲载荷判断失效。红熟名义直拉 12.5 N，扭至 180° 后对应 9.53 N，来自文献试验条件；其他品种、个体直径、成熟度及角度阈值含迁移估计。断离后有效果柄张力归零，未截断的锚点偏移另记。对照中两个步长分别核对了全部 {m["field_480"]["summary"]["steps"]:,}、{m["field_960"]["summary"]["steps"]:,} 个电机指令向量。[果柄扭拉实验](https://doi.org/10.15302/J-FASE-2025643) · [可复现数值](results/finite/metrics.json)

两个频率复用同一高层动作与反馈律；发生实际接触后，反馈可改变逐步电机指令。每个频率内的屏蔽接触对照则逐步重放完全相同的电机指令。两频率的目标接触总法向冲量分别为 {formats([x["summed_target_normal_impulse_Ns"] for x in main])} N·s；各自产生的单连杆峰值为 {formats(d, 2)} N。峰值接近，力的时序和冲量仍有步长敏感性。对其他果实的单连杆峰值分别为 {formats([x["whole_workcell_link_organ_peaks"]["other_fruit"].get("peak_N", 0.0) for x in main], 2)} N。连续的力与位移曲线尚不足以作为真机逐时刻预测。

带果退出判定采用以下可观测量。要求目标在开手前断离，在 3.65–5.12 s 沿腕部退出方向前进至少 50 mm，开手前末 0.22 s 至少 0.10 s 与手有支撑接触，且果心至计划夹持中心的距离 P95 在一枚观测果半径内。仅计入单连杆峰值不超过 20 N 的有限尺寸成品试次。满足上述条件的成品试次为 {mech["validated_target_extractions"]}/{sum(k.split("/")[0] in ("finite", "cradle", "tracked") for k in all_fields)}。支撑接触阈值为 0.05 N。这些工程判据不代表真实收获成功率。

在已有温室夹具的独立回归中，240 Hz 定向加载释放了 2,992/2,992 个唯一在株目标，缺失为 0。另有 56/56 个果柄扭拉台架工况，以及从果心 1 m 释放的两颗散果分别落在水泥与土面的记录。这些数据记录植株和地面子系统能力。当前 LinkBot 工位的直接触碰、带果与断离以本表的成品轨迹计算。[全棚定向释放](results/greenhouse_subsystems/canopy_240hz_cpu_all.json) · [果柄工况](results/greenhouse_subsystems/stem_calibration.json) · [两种地面](results/greenhouse_subsystems/drop.json)

触觉球心估计试次从同一相机球心出发，用指腹接触质心、受力方向和观测半径估计球心，在闭合时用编码器更新腕部动作。原生接触对先汇总接触位置和冲量，控制器只消费这些理想仿真压力观测，不按器官身份筛选，也不读取目标果真实姿态。真手能否提供同等触觉分辨率尚未验证。[触觉估计时序](results/tracked/crop960.npz)

## 计算量与论文表述

本机 Ryzen 9 9950X3D、RTX 5090。成品整棚在 480 Hz 配置下运行 {w["steps"]} 个原生物理步，前 {w["warmup"]} 步预热、后 {w["steps"] - w["warmup"]} 步计时。同机有其他验收作业，测得 {w["timed_steps_s"]:.2f} 物理步/秒，峰值进程 RSS {w["peak_rss_MiB"] / 1024:.2f} GiB，GPU 进程 {w["process_GPU_MiB"]} MiB。若控制为 30 Hz，每次需要 16 个物理步，对应该短测约 {w["timed_steps_s"] / 16:.2f} 个整棚控制步/秒。单株 480、960 Hz 分别为 {m["field_480"]["summary"]["physics_steps_s"]:.2f}、{m["field_960"]["summary"]["physics_steps_s"]:.2f} 物理步/秒。整棚为单次加载与短时求解。另通过公开接口单独选取 {sites[0]["plant"]} 和 {sites[1]["plant"]}，原生回读分别含 {sites[0]["fruit_count"]} 和 {sites[1]["fruit_count"]} 个果实，均带着 46 通道机器人在 960 Hz 前进 32 步。当前机器人没有逐株采摘试验。训练压力主要来自 CPU 接触求解；此处没有策略学习、录像耗时或 GPU 求解吞吐的测量。

可在论文方法中报告供应商约束、各量的推测依据、夹力与成熟度分组、材料对、数值复现误差、适用接触尺度和所有失败试次。评估真机抓力误差、真实果皮损伤和全棚采摘成功率仍需对应实物与独立试验。完整复现包附随机个体参数、SDK 与文献来源、初始相机图像、原始时序、轨迹、视频和 SHA-256 清单。
"""
    (D / "ACCEPTANCE.md").write_text(text)


if __name__ == "__main__":
    write()
