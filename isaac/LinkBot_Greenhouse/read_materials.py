"""Read native material bindings directly from the collision shapes used in the fixtures."""

import json
import os
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdPhysics as P


def attrs(prim, names):
    return {
        n: prim.GetAttribute(n).Get() if prim.GetAttribute(n) else None for n in names
    }


def shape_report(
    stage, crop="/World/Crop", robot="/World/Robot", target="F_R02_P03_T02_02"
):
    root = crop + "/Context/"
    result = {}
    for label, p in [
        ("fruit", stage.GetPrimAtPath(crop + "/SoftFruit/" + target + "/Patch00")),
        ("index_housing", stage.GetPrimAtPath(robot + "/right_hand_index_link3")),
        ("index_pad", stage.GetPrimAtPath(robot + "/right_hand_index_link3_pad")),
        ("leaf", stage.GetPrimAtPath(root + "SimLeaf/L_R02_P03_18")),
        ("pedicel", stage.GetPrimAtPath(root + "SimPedicel/P_" + target[2:])),
    ]:
        rows = {}
        for shape in Usd.PrimRange(p):
            if not shape.HasAPI(P.CollisionAPI):
                continue
            material, _ = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial(
                "physics"
            )
            props = [
                "physics:staticFriction",
                "physics:dynamicFriction",
                "physics:restitution",
                "physxMaterial:frictionCombineMode",
            ]
            row = {
                "material": str(material.GetPath()) if material else None,
                **(
                    attrs(material.GetPrim(), props)
                    if material
                    else dict.fromkeys(props)
                ),
                **attrs(
                    shape,
                    [
                        "physxCollision:contactOffset",
                        "physxCollision:restOffset",
                        "physxCollision:torsionalPatchRadius",
                        "physxCollision:minTorsionalPatchRadius",
                    ],
                ),
            }
            key = json.dumps(row, sort_keys=True)
            if key not in rows:
                rows[key] = dict(**row, shape=str(shape.GetPath()), shape_count=0)
            rows[key]["shape_count"] += 1
        result[label] = list(rows.values())
        assert rows, label
    return result


def read_bench_materials():
    root = Path(__file__).resolve().parent
    stage = Usd.Stage.CreateInMemory()
    crop = "/World/Crop"
    robot = "/World/Robot"
    paths = [
        crop + "/SoftFruit/F_R02_P03_T02_02",
        crop + "/HandMaterials",
        crop + "/Context/SimLeaf/L_R02_P03_18",
        crop + "/Context/SimPedicel/P_R02_P03_T02_02",
        robot + "/Materials",
        robot + "/right_hand_index_link3",
        robot + "/right_hand_index_link3_pad",
    ]
    stage.SetPopulationMask(Usd.StagePopulationMask([Sdf.Path(p) for p in paths]))
    UsdGeom.Xform.Define(stage, crop).GetPrim().GetReferences().AddReference(
        str(root / "physics/scenes/greenhouse_hand.usda")
    )
    UsdGeom.Xform.Define(stage, robot).GetPrim().GetReferences().AddReference(
        str(
            Path(
                os.environ.get("LINKBOT_ASSET", root / "robot/LinkBot_Tomato.usdc")
            ).resolve()
        )
    )
    return shape_report(stage)
