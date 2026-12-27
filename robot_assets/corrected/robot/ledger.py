"""Export a searchable evidence ledger in physical units for the manuscript."""

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

D = Path(__file__).resolve().parent
A = D.parent


def export():
    p = json.loads((D / "parameters.json").read_text())
    pin = p["source"]
    model = next((A / "upstream").rglob("linkbot_bimanual_sdk_description.urdf"))
    tree = ET.parse(model)
    table = []

    def add(n, q, unit, old, new, scope, source):
        table.append([n, q, unit, old, new, scope, source])

    for n, part in p["physical_parts"].items():
        evidence = (
            "厂家单手名义质量约束、分件分配估计"
            if "_hand_" in n
            else "SDK 分件候选值；无独立称量"
        )
        if part["mass_kg"] == 0:
            evidence = "只保留标记坐标系"
        add(n, "mass", "kg", part["old_kg"], part["mass_kg"], part["owner"], evidence)
    for n, j in p["joints"].items():
        elem = tree.find(f"joint[@name='{n}']")
        lim = elem.find("limit")
        add(
            n,
            "positive_motor_effort_limit",
            "N m",
            lim.get("effort"),
            "" if j["mimic"] else j["effort_limit_nm"],
            j["role"],
            "被动机械约束" if j["mimic"] else "工作上限的工程先验",
        )
        for field in ("lower", "upper"):
            add(
                n,
                field + "_limit",
                "rad",
                lim.get(field),
                j[field + "_rad"],
                j["role"],
                "源几何行程与联动限位交集",
            )
        add(
            n,
            "speed_limit",
            "rad/s",
            lim.get("velocity"),
            j["velocity_limit_rad_s"],
            j["role"],
            "G20 左手速度标定及从动比例；右手迁移" if "_hand_" in n else "工作速度先验",
        )
        add(
            n,
            "reflected_armature",
            "kg m^2",
            j.get("base_armature_kg_m2", ""),
            j["armature_kg_m2"],
            j["role"],
            "传动惯量估计，另有原生脉冲试验",
        )
        add(
            n,
            "joint_friction_coefficient",
            "1",
            "",
            j["physx_joint_friction_coefficient"],
            j["role"],
            "PhysX 关节摩擦；与 URDF 库仑力矩量纲不同",
        )
        if not j["mimic"]:
            add(
                n,
                "angular_drive_stiffness",
                "N m/rad",
                "",
                j["stiffness_nm_rad"],
                j["role"],
                "角位置力驱动工程先验",
            )
            add(
                n,
                "angular_drive_damping",
                "N m s/rad",
                "",
                j["drive_damping_nm_s_rad"],
                j["role"],
                "角速度阻尼工程先验",
            )
        sdk = j.get("sdk_reference")
        if sdk:
            add(
                n,
                "reference_deadband",
                "encoder raw",
                "",
                sdk["deadband_encoder_raw"],
                j["role"],
                "SDK 原单位，仅作记录",
            )
    for n in p["pads"]:
        for qty, val, unit in [
            ("normal_stiffness", p["pad_spring_N_m"], "N/m"),
            ("normal_damping", p["pad_damper_Ns_m"], "N s/m"),
            ("travel", p["pad_travel_m"], "m"),
        ]:
            add(n, qty, unit, "", val, "掌侧正常接触", "工程估计；原生定载和卸载复测")
    for mat, start, dyn in [
        ("DragonSkin30", 1.1698132484, 0.9358505987),
        ("SmoothRubber", 0.2790223549, 0.2195585743),
    ]:
        for qty, val in [("static friction", start), ("kinetic friction", dyn)]:
            add(
                mat,
                qty,
                "1",
                "",
                val,
                "R02-P03/T02.02 干表面",
                "逐果有效材料对，静摩擦受外部台架约束、动摩擦估计",
            )
    with (D / "parameter_changes.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            [
                "part_or_pair",
                "quantity",
                "unit",
                "old",
                "new",
                "scope_or_owner",
                "evidence",
            ]
        )
        wr.writerows(table)
    return len(table), pin


if __name__ == "__main__":
    print(export())
