"""Read back the complete hand USD product and export its actual contact parameters."""

import csv
import json
from pathlib import Path
import math
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Tf, Usd, UsdGeom, UsdPhysics as P, UsdShade
from fruit_contact import CONFIG, individual, PADS

here = Path(__file__).resolve().parent
out = here / "results/hand_contact"
out.mkdir(exist_ok=True, parents=True)
stage = Usd.Stage.Open(str(here / "scenes/greenhouse_hand.usda"))
assert (
    UsdGeom.GetStageUpAxis(stage) == "Z"
    and UsdGeom.GetStageMetersPerUnit(stage) == 1
    and P.GetStageKilogramsPerUnit(stage) == 1
)
base = "/Greenhouse"
records = json.loads((here / "build/canopy_organs.json").read_text())
station = json.loads((here / "build/sorting.json").read_text())["bodies"]
fruit = [
    (k, r["id"], r["maturity"], r["plant"], base + "/Context/SimFruit/" + k)
    for k, r in records.items()
    if r["kind"] == "Fruit"
]
fruit += [
    (
        k.replace("-", "_"),
        k,
        r["maturity"],
        "Station",
        base + "/Station/Fruit/" + k.replace("-", "_"),
    )
    for k, r in station.items()
]
assert len(fruit) == 3028 and len({s for _, _, _, s, _ in fruit}) == 133
pads = {}
for label in PADS:
    prim = stage.GetPrimAtPath(base + "/HandMaterials/" + label)
    p = P.MaterialAPI(prim)
    assert prim.GetAttribute("physxMaterial:frictionCombineMode").Get() == (
        "multiply" if label == "DragonSkin30" else "average"
    )
    pads[label] = p.GetStaticFrictionAttr().Get(), p.GetDynamicFrictionAttr().Get()
rows = []
patch_count = 0
for k, fid, m, site, core in fruit:
    root = base + "/SoftFruit/" + k
    p = individual(m, fid)
    skin = stage.GetPrimAtPath(root + "/Surface")
    api = P.MaterialAPI(skin)
    ms = api.GetStaticFrictionAttr().Get()
    mk = api.GetDynamicFrictionAttr().Get()
    assert (
        0 < mk <= ms
        and skin.GetAttribute("physxMaterial:frictionCombineMode").Get() == "average"
    )
    coarse = (
        base
        + ("/Station/" if site == "Station" else "/Context/")
        + "FruitMaterials/"
        + Tf.MakeValidIdentifier(fid)
    )
    basic = stage.GetPrimAtPath(coarse)
    assert basic.GetAttribute("crop:fruitId").Get() == fid
    assert math.isclose(
        P.MaterialAPI(basic).GetStaticFrictionAttr().Get(), ms, rel_tol=1e-6
    )
    original = stage.GetPrimAtPath(core)
    cols = (
        [x for x in original.GetChildren() if x.GetName().startswith("SkinCollider")]
        if site == "Station"
        else [stage.GetPrimAtPath(core + "/Contacts/Skin")]
    )
    assert cols and all(
        UsdShade.MaterialBindingAPI(c).ComputeBoundMaterial("physics")[0].GetPath()
        == basic.GetPath()
        and not P.CollisionAPI(c).GetCollisionEnabledAttr().Get()
        for c in cols
    )
    us = ms * pads["DragonSkin30"][0]
    uk = mk * pads["DragonSkin30"][1]
    low = CONFIG["reference_force_N"]
    high = CONFIG["high_load_N"]
    areas = np.array(
        [
            ConvexHull(
                np.asarray(
                    UsdGeom.Mesh.Get(stage, root + f"/Patch{i:02d}/Contact")
                    .GetPointsAttr()
                    .Get()
                )
            ).area
            for i in range(26)
        ]
    )
    weights = np.clip(
        (areas / areas.mean()) ** CONFIG["sector_area_exponent"],
        *CONFIG["sector_area_weight_limits"],
    )
    kl = basic.GetAttribute("crop:plateStiffnessNPerMm").Get()
    kh = basic.GetAttribute("crop:plateStiffness20NNPerMm").Get()
    initial = 2000 * kl
    stiffness = 2000 * (high - low) / (high / kh - low / kl)
    assert np.allclose(
        [kl, kh, us, uk], [p.k_low, p.k_high, *p.pair("DragonSkin30")], rtol=2e-6
    )
    for i in range(26):
        path = root + f"/Patch{i:02d}"
        cap = stage.GetPrimAtPath(path + "/Contact")
        assert P.CollisionAPI(cap).GetCollisionEnabledAttr().Get()
        assert (
            UsdShade.MaterialBindingAPI(cap)
            .ComputeBoundMaterial("physics")[0]
            .GetPath()
            == skin.GetPath()
        )
        spring = stage.GetPrimAtPath(root + f"/Spring{i:02d}")
        capped = stage.GetPrimAtPath(root + f"/Capped{i:02d}")
        for j in [spring, capped]:
            assert list(map(str, P.Joint(j).GetBody0Rel().GetTargets())) == [core]
            assert list(map(str, P.Joint(j).GetBody1Rel().GetTargets())) == [path]
        k1 = P.DriveAPI.Get(spring, "transX").GetStiffnessAttr().Get()
        aux = P.DriveAPI.Get(capped, "transX")
        k2 = aux.GetStiffnessAttr().Get()
        capforce = aux.GetMaxForceAttr().Get()
        expected = min(1.01 * initial, weights[i] * stiffness)
        small = CONFIG["small_strain_scale"] * initial
        assert np.allclose(
            [k1, k1 + k2, capforce],
            [expected, small, low * (1 - expected / small)],
            rtol=2e-5,
            atol=2e-6,
        )
        for axis in ("transY", "transZ"):
            assert math.isclose(
                P.DriveAPI.Get(spring, axis).GetStiffnessAttr().Get(),
                k1 * CONFIG["shear_to_radial_tangent"],
                rel_tol=2e-6,
            )
        for axis in ("rotY", "rotZ"):
            assert P.DriveAPI.Get(spring, axis).GetStiffnessAttr().Get() > 0
            assert P.DriveAPI.Get(capped, axis).GetMaxForceAttr().Get() > 0
        patch_count += 1
    rows.append(
        dict(
            fruit_id=fid,
            plant=site,
            maturity=m,
            plate_2p45N_N_mm=kl,
            plate_20N_N_mm=kh,
            DragonSkin30_static=us,
            DragonSkin30_kinetic_est=uk,
            SmoothRubber_static=0.5 * (ms + pads["SmoothRubber"][0]),
            SmoothRubber_kinetic_est=0.5 * (mk + pads["SmoothRubber"][1]),
        )
    )
with (out / "fruit_contacts.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def summary(rs):
    return {
        k: dict(
            zip(
                ("min", "p10", "median", "p90", "max"),
                np.percentile([r[k] for r in rs], [0, 10, 50, 90, 100]).tolist(),
            )
        )
        for k in (
            "plate_2p45N_N_mm",
            "plate_20N_N_mm",
            "DragonSkin30_static",
            "DragonSkin30_kinetic_est",
        )
    }


result = dict(
    asset_version=Path(stage.GetRootLayer().subLayerPaths[0]).parent.name,
    fruits=len(rows),
    patches=patch_count,
    radial_drives=patch_count * 2,
    shear_drives=patch_count * 2,
    tilt_drives=patch_count * 4,
    all=summary(rows),
    stages={
        k: dict(
            count=sum(r["maturity"] == k for r in rows),
            **summary([r for r in rows if r["maturity"] == k]),
        )
        for k in CONFIG["initial_plate_stiffness_N_mm"]
    },
)
(out / "asset_audit.json").write_text(json.dumps(result, indent=2))
print(len(rows), patch_count, flush=True)
