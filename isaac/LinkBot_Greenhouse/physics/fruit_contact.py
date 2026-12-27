"""Reproducible individual tomato compression and bilateral Coulomb material pairs."""

from dataclasses import dataclass
from hashlib import blake2b
import json
from math import exp, log1p, sqrt
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "fruit_elasticity.json").read_text())
STIFFNESS = CONFIG["initial_plate_stiffness_N_mm"]
CROP = json.loads((HERE / "canopy_parameters.json").read_text())
SKIN_STATIC = CROP["contact_static_friction"]
SKIN_DYNAMIC = CROP["contact_dynamic_friction"]
PADS = CONFIG["contact_pairs"]
SILICONE = "DragonSkin30"


HOLD = CONFIG["short_hold_relaxation"]


def short_hold_parameters(stage):
    w = HOLD["middle_weight"][stage]
    k1, k2, c2 = [
        (1 - w) * HOLD["early"][key] + w * HOLD["middle"][key]
        for key in ("k1_N_mm", "k2_N_mm", "c2_Ns_mm")
    ]
    # k1 in series with (k2 || c2) at fixed displacement, ignoring slow creep.
    return k1 / (k1 + k2), c2 / (k1 + k2), HOLD["yield_strain_prior"][stage]


TISSUE = {stage: short_hold_parameters(stage) for stage in HOLD["middle_weight"]}


@dataclass(frozen=True)
class FruitContact:
    k_low: float
    k_high: float
    friction_factor: float

    def pair(self, material):
        pair = PADS[material]
        if material == SILICONE:
            return self.friction_factor * pair["static"], self.friction_factor * pair[
                "dynamic"
            ]
        return (
            pair["static"] + 0.5 * SKIN_STATIC * (self.friction_factor - 1),
            pair["dynamic"] + 0.5 * SKIN_DYNAMIC * (self.friction_factor - 1),
        )


def quantile(identifier, property_name):
    digest = blake2b(
        f"fruit-contact-v1/{identifier}/{property_name}".encode(), digest_size=8
    ).digest()
    return (int.from_bytes(digest, "big") + 0.5) / 2**64


def firmness_factor(z, cv):
    normal = NormalDist()
    cutoff = normal.inv_cdf(0.975)
    sigma = sqrt(log1p(cv**2))
    # Normalize the truncated lognormal so the reference remains the arithmetic mean.
    mean = (
        exp(0.5 * sigma**2)
        * (normal.cdf(cutoff - sigma) - normal.cdf(-cutoff - sigma))
        / 0.95
    )
    return exp(sigma * z) / mean


def individual(stage, identifier=None):
    low, high = STIFFNESS[stage], CONFIG["high_plate_stiffness_N_mm"][stage]
    if identifier is None:
        return FruitContact(low, high, 1.0)
    # The two secants share a rank. Marginal population scatter is estimated from Figure 6.
    z = NormalDist().inv_cdf(0.025 + 0.95 * quantile(identifier, "firmness"))
    cv_low, cv_high = CONFIG["firmness_relative_spread"][stage]
    low *= firmness_factor(z, cv_low)
    high = min(high * firmness_factor(z, cv_high), 0.98 * low)
    values = CONFIG["silicone_static_samples"]
    position = quantile(identifier, "surface") * (len(values) - 1)
    i = min(int(position), len(values) - 2)
    measured = values[i] + (values[i + 1] - values[i]) * (position - i)
    return FruitContact(low, high, measured / PADS[SILICONE]["static"])


def material_coefficients(prim, static, dynamic, mode="average"):
    from pxr import Sdf, UsdPhysics

    api = UsdPhysics.MaterialAPI.Apply(prim)
    api.CreateStaticFrictionAttr(float(static))
    api.CreateDynamicFrictionAttr(float(dynamic))
    prim.AddAppliedSchema("PhysxMaterialAPI")
    prim.CreateAttribute(
        "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token
    ).Set(mode)
    return api


def skin_material(prim, profile):
    return material_coefficients(
        prim,
        SKIN_STATIC * profile.friction_factor,
        SKIN_DYNAMIC * profile.friction_factor,
    )


def counterpart(stage, path, static, dynamic, mode="average"):
    from pxr import UsdShade

    mat = UsdShade.Material.Define(stage, path)
    if mode == "multiply":
        a, b = static / SKIN_STATIC, dynamic / SKIN_DYNAMIC
    else:
        a, b = 2 * static - SKIN_STATIC, 2 * dynamic - SKIN_DYNAMIC
    material_coefficients(mat.GetPrim(), a, b, mode)
    return mat


def finger_material(stage, path, material=SILICONE, scale=1.0):
    if scale < 0:
        raise ValueError("Friction scale must be nonnegative")
    spec = PADS[material]
    mode = "multiply" if material == SILICONE or scale != 1.0 else "average"
    return counterpart(
        stage, path, spec["static"] * scale, spec["dynamic"] * scale, mode
    )


def bind_finger_pads(
    stage, collision_paths, material=SILICONE, material_root="/World/HandContact"
):
    """Bind before simulation reset, to the hand's actual fingertip collision shapes."""
    from pxr import UsdShade, UsdPhysics

    shapes = [stage.GetPrimAtPath(path) for path in collision_paths]
    if not shapes or any(
        not p or not p.HasAPI(UsdPhysics.CollisionAPI) for p in shapes
    ):
        raise ValueError("Supply paths to fingertip collision shapes")
    mat = finger_material(stage, material_root + "/" + material, material)
    for prim in shapes:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")
    return mat
