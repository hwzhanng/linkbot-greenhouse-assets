"""Produce the Chinese acceptance record from the frozen native simulation outputs."""

import json
from pathlib import Path

D = Path(__file__).resolve().parent
RESULT = D / "results/product"


def read(p):
    return json.loads(p.read_text())


def fmt(xs, n=3):
    return " / ".join(f"{x:.{n}f}" for x in xs)


def table(rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)


def make():
    m = read(RESULT / "metrics.json")
    mass = m["assembly"]
    g = m["geometry"]
    w = m["whole"]
    ray = [r["p95_mm"] for r in g["pad_center"].values()]
    sweep = [r["p95_mm"] for r in g["sweeps"].values()]
    arms = g["largest_body_p95_mm"]
    b = m["load_960"]
    pad = []
    contact = []
    for hz in (480, 960):
        p = m[f"pad_{hz}"]
        r = read(RESULT / f"material{hz}.json")
        nw = [
            sum(
                abs(i["static_window_ms"][str(ms)] / i["expected_static"] - 1) <= 0.10
                for i in r
            )
            for ms in (20, 40, 80)
        ]
        ni = sum(abs(i["static_instant"] / i["expected_static"] - 1) <= 0.10 for i in r)
        pad.append(
            [
                hz,
                p["cases"],
                f"{p['pass_within_10pct']['static']}/{len(r)}",
                f"{p['pass_within_10pct']['kinetic']}/{len(r)}",
                str(nw),
                f"{ni}/{len(r)}",
                f"{100 * p['worst_relative_error']['static']:.2f}%",
            ]
        )
        for i in m[f"pinch_{hz}"]:
            contact.append(
                [
                    hz,
                    i["maturity"],
                    i["fruit"],
                    *[
                        f"{x['fruit_closure_rel_to_0p2N_mm']:.3f}"
                        for x in i["plateaus"][1:4]
                    ],
                ]
            )
    from collections import defaultdict

    cad = read(RESULT / "cad_rays.json")
    from loads import analyze

    stress = [analyze(RESULT / f"crop{hz}.json") for hz in (480, 960)]
    high = max(v["peak_projected_normal_N"] for v in stress[0]["links"].values())
    extra = read(RESULT / "pinch1920.json")
    shifts = []
    for slow, fast in [(m["pinch_480"], m["pinch_960"]), (m["pinch_960"], extra)]:
        a = [
            r["plateaus"][i]["fruit_closure_rel_to_0p2N_mm"]
            for r in slow
            for i in (1, 2, 3)
        ]
        b2 = [
            r["plateaus"][i]["fruit_closure_rel_to_0p2N_mm"]
            for r in fast
            for i in (1, 2, 3)
        ]
        shifts.append(
            (
                sum(abs(x / y - 1) <= 0.05 for x, y in zip(a, b2)),
                max(abs(x / y - 1) for x, y in zip(a, b2)),
            )
        )
    other = []
    for sub, rates in [
        ("product", (1920,)),
        ("finite", (480, 960)),
        ("guarded", (960,)),
        ("interface", (480,)),
    ]:
        for hz in rates:
            path = D / "results" / sub / f"crop{hz}.json"
            if path.is_file():
                row = read(path)
                load = analyze(path)
                other.append(
                    [
                        sub,
                        hz,
                        round(
                            max(
                                (
                                    v["peak_projected_normal_N"]
                                    for v in load["links"].values()
                                ),
                                default=0.0,
                            ),
                            2,
                        ),
                        row.get("force_retreat_at_s") or "—",
                        round(row["detached_at_s"], 4)
                        if row["detached_at_s"] is not None
                        else "在株",
                        len(row["fractures"]),
                    ]
                )
    events = []
    import csv

    for path in [RESULT, D / "results/lateral", D / "results/delivery"]:
        for h in (480, 960):
            f = path / f"crop{h}.json"
            if not f.exists():
                div = path / f"crop{h}_divergence.json"
                if div.exists():
                    events.append(
                        [
                            path.name,
                            h,
                            "中止",
                            f"{read(div)['time']:.3f} s 触发速度检查",
                            "—",
                            "—",
                            "—",
                        ]
                    )
                continue
            r = read(f)
            totals = defaultdict(float)
            for row in csv.DictReader((path / f"crop{h}_contacts.csv").open()):
                if row["organ"] == r["target"]:
                    totals[row["link"]] += float(row["normal_N"]) / h
            pair = [
                totals["right_hand_thumb_link4_pad"],
                totals["right_hand_index_link3_pad"],
            ]
            events.append(
                [
                    path.name,
                    h,
                    f"{r['detached_at_s']:.3f}"
                    if r["detached_at_s"] is not None
                    else "保持在株",
                    fmt(pair),
                    f"{r['target_surface_torque_impulse_Nms']:.5f}",
                    len(r["fractures"]),
                    ", ".join(v.split("/")[-1] for v in r["ground_contacts"]) or "无",
                ]
            )
    text = f"""# 精细分片指端对照的物理验收记录

2026-11-23。此对照入口为 [LinkBot_SI.usdc](LinkBot_SI.usdc)，版本由压缩包中的 SHA-256 清单标识。以下结论来自原生 Isaac Lab 时间步、力传感读数、配对对照和独立 CAD 距离计算。力学含义限于目前列出的材料和姿态；本棚缺少实物称量、实指摩擦和真机抓力曲线。

完整复现包另附共用指腹、质量和驱动的较低计算量入口 [linkbot.usda](linkbot.usda)。下面六项使用烘焙为单文件的完整 CAD 硬壳和外露指端；遮挡工位表中 `product` 是该版侧向进场，`lateral` 和 `delivery` 分别是较低计算量版的侧向和测绘进场。[较低计算量版实测](results/delivery/metrics.json)

**整体验收未通过。** 机器人可安装，质量和惯量能从求解器回读，台架可复现不同成熟度的夹压和具名材料的滑移。在株夹果的 480 Hz 试次中，单个指腹出现 {high:,.0f} N，明显超出模型支持的 20 N 以及该手指的工作能力。该次断离已判为无效。两步长尚未给出可信、一致的夹取并带果退出结果。论文可使用台架数据及失败分析，开放式抓取力与成功率不能据此定量认定。

独立打开交付文件时，根图层明确声明米、千克和 Z 轴向上。用同一个米制 Z-up 场景分别引用实验归档和成品，再展开比较，两个完整场景具有相同的 SHA-256。[组合等价性核验](si_equivalence.json)

## 六项验收

| 项目 | 实际执行 | 结果及边界 |
|---|---|---|
| 1　物理量账本及运行覆盖 | 逐件保存旧、新质量、质心、完整惯量及归属。核对 USD、首次 reset、首步、回驱与载荷恢复后的原生张量。 | 米、kg、N、N·m；总质量 {mass["total_kg"]:.5f} kg，左右单手各 {mass["hand_kg"]["left"]:.3f}、{mass["hand_kg"]["right"]:.3f} kg。单件质量回读最大误差 {mass["max_mass_readback_error_kg"]:.2g} kg。[账本](parameters.json) · [张量](results/product/bench480.json) |
| 2　质量、惯量与机构 | {mass["native"]["bodies"]} 个刚体、{mass["dofs"]} 个自由度，含 46 个独立驱动、10 个从动轴、10 个指腹压缩滑块；固定指尖为坐标系。无接触台架中逐轴单独往返并从被动端加载。碰撞子树只在自由机构辨识时移出，完整碰撞另行用自碰、负载斜坡和整棚复核。 | {mass["moves_bidirectional"]}/46 个通道通过双向运动判据。从动关系最大角误差 {mass["mimic_max_rad"]:.6f} rad。固定件合并与指腹质量拆分前后，总质心偏差 {mass["com_delta_m"]:.2g} m，惯量矩阵差的 Frobenius 范数 {mass["inertia_delta_kgm2"]:.2g} kg·m²。 |
| 3　静力、惯量与驱动 | 三种姿态，各取空载和 0.5 kg 砝码。独立扭簧反力与自由落转重力矩同理论比较。测量四个主动轴的斜坡、反向和阶跃，记录按限幅驱动模型估计的饱和时长、角速度与机械功。[伺服时序](results/product/servo480.npz) 另在真实整机被动指关节施加 0.03 N·m、两臂轴施加 1 N·m。 | 960 Hz 六个静力工况的最大绝对偏差 {b["static_spring_max_Nm"]:.3g} N·m，自由落转交叉检查 {b["gravity_via_freefall_max_Nm"]:.3g} N·m。四个脉冲响应最大相对差 {100 * b["max_acceleration_relative"]:.2f}%。热态持续扭矩和实机延迟尚无匹配真值。[六个载荷](results/product/balance960.json) · [回驱脉冲](results/product/free960.json) |
| 4　碰撞几何、自碰撞 | {g["parts"]} 个实体，共 {g["queries"]:,} 行首碰记录。两种 CAD 参照检查十个指腹，包括 1.5 mm 半径扫球。另检查 {g["endpoint_total"]} 个单轴端点和连续组合运动。 | 指腹中央法向 P95 为 {min(ray):.3f}–{max(ray):.3f} mm，小球对独立 CAD 距离 P95 为 {min(sweep):.3f}–{max(sweep):.3f} mm。整节最差 P95 为 {arms[0]:.2f} mm（{arms[1]}）。{g["endpoint_contacts"]}/{g["endpoint_total"]} 个极限姿态报告自接触。[含漏碰和额外命中的逐件表](results/product/geometry.json) · [连续自碰](results/product/self_motion.json) |
| 5　挤压、回弹与摩擦 | 指腹对刚板、可替换材料滑台、果体双板、真实拇食指指腹对同一果体分别加载。两步长均保留力、位移及原始时序。 | 见下表。材料是具名候选；指腹压缩模型是一自由度弹簧阻尼，不能从这些结果推算局部压力或瘀伤面积。 |
| 6　接入温室、保留失败 | 整棚原生求解和单株遮挡采摘分别运行。采摘包含 RGB-D 定位、双指接近、闭合、扭拉、退出和松开。同一工位按 480 和 960 Hz 重跑。 | 棚内加载 {w["plants"]} 株、{w["fruit"]:,} 个在株果、{w["patches"]:,} 个果面面片。相同指令屏蔽机器人–植株接触时，两频率对照均为 0 条机器人–器官接触、目标均保持在株。断离途径及时间对路径和步长敏感。[轨迹、命令、逐器官接触和腕部反力](results/product) |

硬壳新增保留三角面连通性的局部凸体，避免把同一空间隔间中原本分离的曲面填平。61 件实体的原始 CAD 与原生碰撞体逐射线对照，整节 P95 最差降至 {arms[0]:.3f} mm。少数贯通孔和凹腔的首碰仍有大误差；最大为 {max(v["max_mm"] for v in cad.values()):.1f} mm。{sum(v["false_hit"] for v in cad.values())} 条射线发生额外命中、{sum(v["true_miss"] for v in cad.values())} 条漏碰，分母 {sum(v["total"] for v in cad.values()):,}。最大轴向差发生在 L3 的孔边，该首碰点距真实 CAD 表面约 0.15 mm。孔边深度跳变与最近表面偏差分别归档。[独立 CAD 真值和逐射线原始值](results/product/cad_rays.csv)

## 物理量来源与数值试错

SDK 组合包的两只手原各为 1.000 kg，其中每只手把 50 g 赋予指尖标记；厂家原始手模型逐件求和约 0.198 kg。重建时将标记改为空坐标系，保留腕部转接件及对应载荷。指关节的原组合 effort 曾统一为 100 N·m，现按各轴的工作力矩先验设置。手指与底座的刚体接触不通过脚本设置位姿。左 G20 台架的速度与编码器死区分别保存在参数账本；低层角度控制接受 SI 指令，原始编码器死区保留在 SDK 单位。厂家最大指端力不能直接识别各轴持续力矩。

无折算惯量的从动轴在一次 960 Hz 接触中出现数值发散；在从动轴增加 0.00005 kg·m² 折算惯量后重新验证了力矩回驱。0.00015 kg·m² 对照也保留。单片合并指腹顶层能够改善起滑复现，却填平了部分 CAD 槽，部分指腹中心误差超过 2.6 mm。最终指腹按实际足印切分，并在同一几何上复核起滑。果面干湿状态、迟滞和动摩擦没有本机实测值，文中按试验工况报告。

## 指腹和果实

指腹刚度 12,000 N/m、阻尼 4 N·s/m、最大压缩 2.5 mm 均为工程估计。2 和 10 N 的单指弹簧理论位移为 0.167 和 0.833 mm。固定滑台给逐样本的目标有效系数；R02-P03/T02.02 对 Dragon Skin 30 为静 1.170、动 0.936，对普通光滑橡胶为静 0.279、动 0.220。两种材料均在同一指腹几何上测试。原始硅胶文献在自重和 30 mm/min 条件下得到 10 个样本的静摩擦范围 1.15–1.79；10 N 与高速滑动属于外推。对 46 个手臂和手指指令分别保留 SI 限位和扭矩。厂家单手约 1.2 kg 约束整手预算，掌部取 55%、拇指 13%、其余每指 8%。分件惯量用 SDK 张量旋转、缩放，内部质量分布仍是估计。运动限速映射自 SDK 左侧 G20，右侧为迁移值。[L20 厂家规格](https://www.linkerhand.com/details/LinkerHandL20/) · [硅胶拉滑原始研究](https://doi.org/10.25165/j.ijabe.20221502.6672) · [普通橡胶原始研究](https://doi.org/10.1002/fsn3.986)

静摩擦采用 0.45 倍法向载荷每秒的切向载荷斜坡。在运动超过 60 µm 且速度超过 2 mm/s 的首步，计算其前 40 ms 内切向加载冲量与实测法向冲量之比。20、80 ms 复算及首步瞬时比值用于量化法向力波动的影响。动摩擦根据规定滑速和滑块动量变化计算。工程排错线为相对目标 10%。

| Hz | 工况数 | 静摩擦通过 | 动摩擦通过 | 20/40/80 ms 通过数 | 瞬时比值通过 | 40 ms 最大偏差 |
|---:|---:|---:|---:|---|---|---:|
{table(pad)}

下表使用成品右拇指和右食指的碰撞面、原生指腹关节，以及对应 ID 的 26 块果面和支撑。以 0.2 N 轻预载为零点，从两侧夹台闭合量扣除两指腹压缩，得到沿压轴的果体闭合量。每个成熟度各取一个实际果体，数字用于验证不同载荷的耦合行为。[480 Hz 双指夹压](results/product/pinch480.json) · [960 Hz 双指夹压](results/product/pinch960.json)

| Hz | 成熟度 | 实例 | 2.45 N，mm | 10 N，mm | 20 N，mm |
|---:|---|---|---:|---:|---:|
{table(contact)}

步长减半后，将三种成熟度和三档力的 9 个连续变形指标与细步长结果比较。以 5% 为数值收敛排错线，480→960 Hz 为 {shifts[0][0]}/9，最大变化 {100 * shifts[0][1]:.1f}%；960→1920 Hz 为 {shifts[1][0]}/9，最大变化 {100 * shifts[1][1]:.1f}%。1920 Hz、每侧 20 N 的绿熟、粉红、红熟果闭合量依次为 {fmt([r["plateaus"][3]["fruit_closure_rel_to_0p2N_mm"] for r in extra])} mm。各只有一个果实实例；不能据此估计生物学总体方差。[1920 Hz 原始台架](results/product/pinch1920.json)

独立整果平板和圆头台架在每种步长运行 {m["fruit_960"]["compression_cases"]} 种压缩及 {m["fruit_960"]["friction_cases"]} 组材料工况，覆盖七档成熟度。该红熟果在 960 Hz 下的平板结果是 {fmt(m["fruit_960"]["red_platen"].values())} mm。文献提供绿熟、粉红、红熟三档端点，其余成熟阶段、个体差异、动摩擦和卸载参数含工程假设。该模型没有经实测确认的组织损伤阈值。[整果原始研究](https://doi.org/10.3965/j.ijabe.20160906.1999) · [果柄扭拉原始研究](https://doi.org/10.15302/J-FASE-2025643)

## 遮挡采摘与步长

工位 R02-P03 共有 27 颗在株果实。输入是 Isaac Sim 存档的 RGB、光轴深度和相机外参，给定选果像素后估计球心。遮挡比例约 60.1%，初始球心误差约 9.6 mm。安装和进场方向使用测绘场景作粗筛。闭环使用关节状态和指腹接触；全分辨率状态、断离状态和器官 ID 用于事后核对。记录的腕部反力包含运动与重力，同电机命令的无接触对照保留在原始张量中。下表的数值是每个手指对目标果的累计法向冲量，不是单帧夹力。

| 试次 | Hz | 目标断离时间 s | 拇指 / 食指 N·s | 果面耦合力矩冲量 N·m·s | 断离总数 | 目标落点碰撞体 |
|---|---:|---|---:|---:|---:|---|
{table(events)}

完整硬壳版在 480 / 960 Hz 对目标果的各接触点法向力之和，峰值分别为 {fmt([r["peak_summed_normal_N"] for r in stress], 1)} N；矢量合力峰值分别为 {fmt([r["peak_net_reported_contact_N"] for r in stress], 1)} N。逐指峰值和超过 20 N 的累计时长保存在机器可读汇总中。文献夹压曲线只核到单侧 20 N。超过量程的接触只能作为模型应力测试，不能作为番茄耐压或真手抓力的实验证据。

离层的直拉强度、扭转角和各果柄阈值写入每次记录。原始轨迹中 stem 的三列依次为扭转角（rad）、有效轴向拉力（N）和连接标志。断离后经果柄传递的力为零，锚点间距乘刚度的几何外推另存为 stem_gap_equivalent_N。邻果、叶、果穗、排水槽或栽培基质均按系统报告的真实接触保留。视频将同一时序在 Isaac Sim 6.0.1 RTX 中回放，包括目标果面 26 个变形体。不同路径和步长里的滑落、误碰和提前断离均计入观察结果。整棚运行验证同时加载与求解，逐株抓取成功率尚无 132 株独立测试依据。

## 附加实际接触试次

同工位重复了更细步长、连续凸面的末节近似、原生柔顺接触和接触力触发退回。下表中的峰值是目标果单个机器人连杆的逐步最大法向力，零表示该试次没有报告手与目标果接触。表内单列试次的配置不会替代成品试次。力保护也会因邻近器官触碰而触发。

| 试次目录 | Hz | 单连杆峰值 N | 主动退回时刻 s | 目标断离时刻 s | 总断离数 |
|---|---:|---:|---|---|---:|
{table(other)}

## 计算成本与可发表边界

本机 AMD Ryzen 9 9950X3D、RTX 5090，Isaac Lab 2.3.2、Isaac Sim 5.1、CPU TGS。整棚 {w["steps"]} 步（预热 {w["warmup"]}，计时 {w["steps"] - w["warmup"]}），测得 {w["timed_steps_s"]:.2f} 物理步/秒，进程峰值 RSS {w["peak_rss_MiB"] / 1024:.2f} GiB，GPU 进程占用 {w["process_GPU_MiB"]} MiB。480 Hz、30 Hz 控制需要每次动作 16 个物理步；按该次短测约 {w["timed_steps_s"] / 16:.2f} 个整棚控制步/秒。同一主机当时还运行其他验收作业。数字不含 RGB 渲染、策略推理或反向传播。单株两次短测为 {m["field_480"]["summary"]["physics_steps_s"]:.1f} 和 {m["field_960"]["summary"]["physics_steps_s"]:.1f} 物理步/秒。为避免把开发机负载外推到训练集群，保留每步计时时序和内存读数。

论文中可报告厂家与文献的来源、名义参数、仿真总体分布、台架读数、步长和失效样例。单手称重、分件质心、传动摩擦、持续抓力、真实指皮材料、湿度和整株扭拉曲线的本机预测误差仍然未知。夹压台架和摩擦台架均使用真实物理步，结果只能直接支持对应载荷、材料和测量定义。尤其是指腹中心、边缘和整机接触精度应分开引用。[完整机器可读汇总](results/product/metrics.json)
"""
    (D / "CAD_CONTACT.md").write_text(text)


if __name__ == "__main__":
    make()
