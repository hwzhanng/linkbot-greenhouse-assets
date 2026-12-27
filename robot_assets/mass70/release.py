"""Summarize matched native runs and package the estimated-mass robot."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import sys

import numpy as np

D = Path(__file__).resolve().parent
BASE = D.parent / "dynamic"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def publish():
    sys.path.insert(0, str(BASE))
    from loads import analyze
    from removal import assess

    old, new = (read(D / f"native_{s}.json") for s in ("sdk", "mass70"))
    mass = read(D / "mass_model.json")
    assert read(D / "scope_check.json")["other_composed_content_identical"]
    assert (
        mass["revised_asset_sha256"]
        == new["asset_sha256"]
        == sha(D / "LinkBot_Tomato.usdc")
    )
    assert old["asset_sha256"] == mass["original_asset_sha256"]
    assert abs(new["initial"]["total_kg"] - 70.0) < 1e-5
    with np.load(D / "native_sdk.npz") as a, np.load(D / "native_mass70.npz") as b:
        assert np.array_equal(a["names"], b["names"]) and np.array_equal(
            a["commands"], b["commands"]
        )
        slide = np.array([n.endswith("_compliance") for n in a["names"]])
        assert slide.sum() == 10
        qdiff = np.abs(a["q"] - b["q"])
        wdiff = np.abs(a["wrist"] - b["wrist"])
        paired = dict(
            max_rotary_difference_rad=float(qdiff[:, ~slide].max()),
            max_pad_travel_difference_m=float(qdiff[:, slide].max()),
            max_wrist_force_component_difference_N=float(wdiff[:, :3].max()),
            max_wrist_moment_component_difference_Nm=float(wdiff[:, 3:].max()),
            matched_joint_commands=True,
        )
    floor = -1.2515000104904174
    old_h = old["initial"]["whole_world_com_m"][2] - floor
    new_h = new["initial"]["whole_world_com_m"][2] - floor
    profiles = {}
    for name, root in (("old", BASE / "results/tracked"), ("70kg", D / "greenhouse")):
        path = root / "crop960.json"
        r = read(path)
        assert (
            r["hz"] == 960
            and r["steps"] == 5568
            and r["tactile_sphere_tracking"]
            and not r["filtered_control"]
        )
        if name == "70kg":
            assert r["asset_sha256"] == new["asset_sha256"]
        l = analyze(path)
        profiles[name] = dict(
            hz=r["hz"],
            steps=r["steps"],
            id=r["id"],
            plants_fruits=r["fruit_count"],
            detach_s=r["detached_at_s"],
            ground=r["ground_contacts"],
            fractures=r["fractures"],
            target_max_single_link_normal_N=max(
                (v["peak_projected_normal_N"] for v in l["links"].values()), default=0.0
            ),
            total_target_normal_impulse_Ns=sum(
                v["normal_impulse_Ns"] for v in l["links"].values()
            ),
            held_at_exit=assess(path)["held_through_withdrawal"],
            asset_sha256=r["asset_sha256"],
        )
    result = dict(
        isaac_lab="2.3.2",
        isaac_sim_physics="5.1",
        solver="PhysX CPU TGS",
        world_fixed=True,
        standalone_floor_top_z_m=floor,
        home_whole_com_height_m={"old": old_h, "70kg": new_h},
        fixed_mount_comparison=paired,
        greenhouse=profiles,
        unweighed=True,
    )
    (D / "checks.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )

    def event(r):
        return "保持在株" if r["detach_s"] is None else f"{r['detach_s']:.3f} s"

    def hits(r):
        return "、".join(path.rsplit("/", 1)[-1] for path in r["ground"]) or "无"

    field_table = "\n".join(
        f"| {label} | {event(r)} | {r['target_max_single_link_normal_N']:.2f} | {r['total_target_normal_impulse_Ns']:.2f} | {hits(r)} | {'是' if r['held_at_exit'] else '否'} |"
        for label, r in zip(("原配置", "70 kg 配置"), profiles.values())
    )
    text = f"""# LinkBot 固定工位的 70 kg 整机质量假设

在 Isaac Sim 中打开同目录的 [standalone.usda](standalone.usda)，或用本目录的 [robot.py](robot.py) 将 [机器人](LinkBot_Tomato.usdc) 引入 Isaac Lab。独立文件使用米、千克、Z 向上，手臂、灵巧手、果实与接触材料沿用此前验收的配置。

## 来源和质量归属

原组合 URDF 的 `base_link` 同时承载下部底盘、中央立柱与肩部安装结构。文件赋值 {mass["original_base"]["mass"]:.5f} kg，原整机仿真回读 {old["initial"]["total_kg"]:.5f} kg。STL 整件约 570 × 570 × 1326 mm，存在未闭合部分。按连通的 CAD 面辨认出 550 × 550 mm 的底部平台、其下框架及 90 × 60 × 1100 mm 的中央立柱。[固定版本 URDF](https://github.com/hwzhanng/linkagent/tree/{mass["source_commit"]}/botSDK/urdf/02_project_derived/ros2_packages/linkbot_bimanual_sdk_description)

操作方根据实物结构估计整机约 70 kg。模拟将该值用作假设，保留原始基座的质量、质心与惯量贡献，再把 {mass["extra_kg"]:.3f} kg 附加质量按 75% 和 25% 分布于底部平台/框架（{mass["extra_deck_kg"]:.3f} kg）和中央立柱（{mass["extra_column_kg"]:.3f} kg）。新增量采用各结构包围范围内的均布等效质量，合并时用平行轴定理计算完整转动惯量。75/25 和内部密度分布由建模者选定，材料牌号、壁厚、实机分件质量和真实重心仍待测量。厂家另列的 60 kg 选配差速底盘属于 Linker Humanoid V2，其规格不能确认本台 LKLS73 安装总成的质量。[厂家产品规格](https://www.linkerbot.cn/details/LinkerHumanoid/)

| 质量与重心 | 原配置 | 70 kg 假设 |
|---|---:|---:|
| Isaac 回读整机 kg | {old["initial"]["total_kg"]:.4f} | {new["initial"]["total_kg"]:.4f} |
| Isaac 回读基座总成 kg | {old["initial"]["base_kg"]:.4f} | {new["initial"]["base_kg"]:.4f} |
| 其余连杆、腕部及双手合计 kg | {mass["other_links_kg"]:.4f} | {mass["other_links_kg"]:.4f} |
| 模型初始姿态整机质心距展示地面 m | {old_h:.4f} | {new_h:.4f} |

独立保存初始和末步的原生张量。对全部连杆核对了质量、局部质心和完整惯量。相同的 70 kg 配合不同内部配重会给出不同重心；附加质量分给底部的比例分别为 60%、75%、90% 时，基座总成质心的局部 z 分别为 {", ".join(f"{x['com'][2]:.3f}" for x in mass["sensitivity_same_total"].values())} m，原点在根连杆坐标系。[分配与敏感性计算](mass_model.json) · [完整 USD 内容差异核对](scope_check.json)

## 固定基座验收

Isaac Lab 2.3.2、Isaac Sim 5.1、CPU PhysX TGS，960 Hz。两个配置使用各自可独立打开的米制场景，均为 69 个刚体、66 个自由度、46 个主动通道。在相同的 256 个物理步中施加相同的关节目标，右肘向 +0.10 rad 移动。第 96–191 步在右腕施加向下 10 N 的外力。两版末步右肘分别为 {old["R4_end_rad"]:.7f} 和 {new["R4_end_rad"]:.7f} rad。全部转动关节最大轨迹差 {paired["max_rotary_difference_rad"]:.2g} rad，腕部反力分量最大差 {paired["max_wrist_force_component_difference_N"]:.2g} N。基座通过固定关节连接世界。该验收适用于固定工位的手臂和手部开发。底盘自由运动、轮地摩擦、地面载荷分配和倾覆稳定性均需另行建模和验证。[配对试验](checks.json)

## 遮挡番茄实跑

在 R02-P03 工位对同一颗红熟果 R02-P03/T02.02，沿用相同的存档 RGB-D、初始选果像素及触觉更新算法。两个频率相同的闭环试次各执行 5,568 个原生物理步，工作区包含整株 27 颗在株果。此处比较同一任务下的实际结果；全棚短测和历史采摘视频各自保留原质量配置的身份。

| 配置 | 目标断离时刻 | 单连杆目标峰值 N | 目标累计法向冲量 N·s | 接触槽/地面 | 持果退出 |
|---|---|---:|---:|---|---|
{field_table}

每个版本仅此一次闭环试次。接触和反馈对步长及微小数值差异敏感，试次间的抓取结局无法单独辨识底盘质量效应，也不足以估计成功率。果实夹压曲线、指皮摩擦和果柄断离的实物预测精度仍未知。[70 kg 试次逐步接触记录](greenhouse/crop960_contacts.csv) · [隐含物理参数审计](HIDDEN_PARAMETERS.md)

## 复现

将本目录置于既有完整复现包的 `robot_assets/mass70`。使用项目 USD 环境运行 `build_mass.py` 可由旧版和固定提交的 STL 重新分配质量。在各自的 Isaac Lab 环境中执行 `check_mount.py --headless --asset-dir . --output native_mass70.json` 复现固定台架。完整温室试次从本目录执行下列命令。

```bash
export LINKBOT_ASSET="$PWD/LinkBot_Tomato.usdc"
export LINKBOT_RESULTS="$PWD/greenhouse"
export LINKBOT_APPROACH=cradle LINKBOT_TACTILE_CENTER=1
../dynamic/run.sh crop --hz 960
```
"""
    (D / "README.md").write_text(text)
    files = [
        D / n
        for n in (
            "LinkBot_Tomato.usdc",
            "standalone.usda",
            "robot.py",
            "greenhouse_robot.py",
            "parameters.json",
            "mass_model.json",
            "checks.json",
            "README.md",
            "build_mass.py",
            "check_mount.py",
            "release.py",
            "check_scope.py",
            "scope_check.json",
            "native_sdk.json",
            "native_sdk.npz",
            "native_mass70.json",
            "native_mass70.npz",
            "HIDDEN_PARAMETERS.md",
            "check_hidden.py",
            "hidden_native.json",
            "check_sliding.py",
            "hidden_sliding.json",
            "contact_audit.py",
            "hidden_contacts.json",
        )
    ]
    files += [
        D / "greenhouse" / n
        for n in (
            "motion.json",
            "crop960.json",
            "crop960.npz",
            "crop960_contacts.csv",
        )
    ]
    entries = {"robot_assets/mass70/" + str(p.relative_to(D)): p for p in files}
    for p in (D.parent / "upstream").rglob("LICENSE"):
        entries["robot_assets/" + str(p.relative_to(D.parent))] = p
    dest = D.parent / "LinkBot_LKLS73_L20_70kg_estimate.zip"
    temp = dest.with_suffix(".partial.zip")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=3) as z:
        checks = []
        for name, path in entries.items():
            checks.append(f"{sha(path)}  {name}")
            z.write(path, name)
        z.writestr("SHA256SUMS", "\n".join(checks) + "\n")
    with ZipFile(temp) as z:
        assert z.testzip() is None
        for name, path in entries.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == sha(path)
    temp.replace(dest)
    dest.with_suffix(".sha256").write_text(f"{sha(dest)}  {dest.name}\n")


if __name__ == "__main__":
    publish()
