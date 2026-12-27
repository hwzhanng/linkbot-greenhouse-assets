"""Dry rigid substrate material priors (native single-surface coefficients)."""

from pxr import UsdPhysics, UsdShade

# Pair friction with tomato skin uses arithmetic mean. Restitution uses the scene's average rule.
PROFILES = {
    "Packing_slab": ("SealedConcrete", 0.50, 0.40, 0.04),
    "Floor___compacted_sandy_loam": ("CompactedSoil", 0.66, 0.50, 0.02),
    "Coir_slab": ("Coir", 0.72, 0.56, 0.02),
    "Drain_trough": ("SheetMetal", 0.35, 0.28, 0.04),
}


def bind_substrates(stage, context):
    groups = list(stage.GetPrimAtPath(context).GetChildren())
    counts = {}
    for prefix, (name, static, kinetic, bounce) in PROFILES.items():
        matched = [p for p in groups if p.GetName().startswith(prefix)]
        if not matched:
            continue
        material = UsdShade.Material.Define(
            stage, context + "/SubstrateMaterials/" + name
        )
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(kinetic)
        api.CreateRestitutionAttr(bounce)
        for p in matched:
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                material, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
        counts[name] = len(matched)
    return counts


def check_substrates(stage, context):
    """Read resolved material bindings, including when loading a selected-plant mask."""
    from pxr import Usd

    result = {}
    groups = list(stage.GetPrimAtPath(context).GetChildren())
    for prefix, (name, static, kinetic, bounce) in PROFILES.items():
        group = next(prim for prim in groups if prim.GetName().startswith(prefix))
        collider = next(
            prim
            for prim in Usd.PrimRange(group)
            if prim.HasAPI(UsdPhysics.CollisionAPI)
        )
        material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial(
            "physics"
        )
        if not material or material.GetPrim().GetName() != name:
            raise ValueError(f"Missing substrate binding on {collider.GetPath()}")
        api = UsdPhysics.MaterialAPI(material.GetPrim())
        actual = [
            api.GetStaticFrictionAttr().Get(),
            api.GetDynamicFrictionAttr().Get(),
            api.GetRestitutionAttr().Get(),
        ]
        if max(abs(x - y) for x, y in zip(actual, (static, kinetic, bounce))) > 1e-6:
            raise ValueError(
                f"Wrong substrate values on {collider.GetPath()}: {actual}"
            )
        result[name] = dict(
            collider=str(collider.GetPath()), native_static_dynamic_restitution=actual
        )
    return result
