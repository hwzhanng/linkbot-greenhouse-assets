"""Cross-check all on-vine material bindings, masses, springs and harvest parameters."""

import csv, json, os, sys
from pathlib import Path
import numpy as np
from pxr import Usd, UsdPhysics as P, UsdShade

ROOT = Path(__file__).resolve().parent
C = ROOT / "physics"
sys.path.insert(0, str(C))
from fruit_contact import individual, SILICONE, TISSUE, CONFIG
from stem_response import MODEL


def run():
    output = Path(os.environ.get("LINKBOT_RESULTS", ROOT / "runs/population"))
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((C / "build/canopy_organs.json").read_text())
    values = json.loads((C / "build/canopy_physics_values.json").read_text())
    stage = Usd.Stage.Open(str(C / "scenes/greenhouse_hand.usda"))
    robot = Usd.Stage.Open(str(ROOT / "robot/LinkBot_Tomato.usdc"))
    collider = robot.GetPrimAtPath("/Robot/right_hand_index_link3_pad/OuterSupport")
    pad, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
    m = P.MaterialAPI(pad.GetPrim())
    pad_mu = [m.GetStaticFrictionAttr().Get(), m.GetDynamicFrictionAttr().Get()]
    items = []
    mass_errors = []
    friction_errors = []
    spring_errors = []
    num_patches = 0
    for k, r in sorted(records.items()):
        if r["kind"] != "Fruit":
            continue
        root = "/Greenhouse/SoftFruit/" + k
        core = stage.GetPrimAtPath("/Greenhouse/Context/SimFruit/" + k)
        assert core and P.RigidBodyAPI(core)
        mass = P.MassAPI(core).GetMassAttr().Get()
        patches = [
            p
            for p in stage.GetPrimAtPath(root).GetChildren()
            if p.GetName().startswith("Patch")
        ]
        assert len(patches) == 26
        num_patches += len(patches)
        binding = stage.GetPrimAtPath(root + "/Surface")
        profile = individual(r["maturity"], r["id"])
        small_k = CONFIG["small_strain_scale"] * 2000 * profile.k_low
        low, high = CONFIG["reference_force_N"], CONFIG["high_load_N"]
        base_k = 2000 * (high - low) / (high / profile.k_high - low / profile.k_low)
        wlo, whi = CONFIG["sector_area_weight_limits"]
        actual_k = []
        for p in patches:
            sector = p.GetName().removeprefix("Patch")
            spring = stage.GetPrimAtPath(root + "/Spring" + sector)
            cap = stage.GetPrimAtPath(root + "/Capped" + sector)
            radial = P.DriveAPI(spring, "transX").GetStiffnessAttr().Get()
            extra = P.DriveAPI(cap, "transX")
            capped = extra.GetStiffnessAttr().Get()
            max_force = extra.GetMaxForceAttr().Get()
            spring_errors.append(abs((radial + capped) / small_k - 1))
            assert (
                min(wlo * base_k, 1.01 * 2000 * profile.k_low) * (1 - 1e-6)
                <= radial
                <= min(whi * base_k, 1.01 * 2000 * profile.k_low) * (1 + 1e-6)
            )
            assert abs(max_force - low * (1 - radial / small_k)) < 1e-5
            actual_k.append(radial)
            mass += P.MassAPI(p).GetMassAttr().Get()
            geom = p.GetChild("Contact")
            mat, _ = UsdShade.MaterialBindingAPI(geom).ComputeBoundMaterial("physics")
            assert mat.GetPrim() == binding and P.CollisionAPI(geom)
        mass_errors.append(abs(mass - values[k]["mass_kg"]))
        m = P.MaterialAPI(binding)
        mu = (
            np.array(
                [m.GetStaticFrictionAttr().Get(), m.GetDynamicFrictionAttr().Get()]
            )
            * pad_mu
        )
        friction_errors.append(max(abs(mu - profile.pair(SILICONE))))
        ped = values["P_" + k[2:]]
        scale = ped["break_force_N"] / 47.085
        form = TISSUE[r["maturity"]]
        az = stage.GetPrimAtPath("/Greenhouse/Context/Joints/AZ_" + k[2:])
        kt = P.DriveAPI(az, "transX").GetStiffnessAttr().Get()
        items.append(
            dict(
                id=r["id"],
                plant=r["plant"],
                maturity=r["maturity"],
                total_kg=mass,
                min_sector_radial_high_load_N_m=min(actual_k),
                max_sector_radial_high_load_N_m=max(actual_k),
                nominal_plate_2p45N_N_mm=profile.k_low,
                nominal_plate_20N_N_mm=profile.k_high,
                pad_dry_static=mu[0],
                pad_dry_kinetic=mu[1],
                pad_wet_scenario_kinetic=mu[1] * (1 - CONFIG["wet_friction_reduction"]),
                relax_fraction=form[0],
                relax_s=form[1],
                set_onset_radial_strain=form[2],
                axial_spring_N_m=kt,
                zero_twist_pull_threshold_N=MODEL["tensile_N"][0]
                * MODEL["maturity_factor"][r["maturity"]]
                * scale,
                torsion_threshold_Nm=MODEL["torsion_limit_Nm"][r["maturity"]]
                * scale**1.5,
                bending_threshold_Nm=ped["break_torque_Nm"],
            )
        )
    with (output / "fruit_parameters.csv").open("w") as f:
        w = csv.DictWriter(f, items[0].keys())
        w.writeheader()
        w.writerows(items)
    out = dict(
        plants=len({r["plant"] for r in items}),
        fruits=len(items),
        patches=num_patches,
        max_sector_stiffness_relative_error=max(spring_errors),
        max_mass_error_kg=max(mass_errors),
        max_dry_pair_error=max(friction_errors),
        unique_dry_friction=len({r["pad_dry_static"] for r in items}),
        unique_plate_stiffness=len({r["nominal_plate_2p45N_N_mm"] for r in items}),
    )
    (output / "population.json").write_text(json.dumps(out, indent=2) + "\n")
    assert max(spring_errors) < 1e-6
    assert out["plants"] == 132 and len(items) == 2992 and num_patches == 77792
    assert out["max_mass_error_kg"] < 1e-6 and out["max_dry_pair_error"] < 1e-6


if __name__ == "__main__":
    run()
