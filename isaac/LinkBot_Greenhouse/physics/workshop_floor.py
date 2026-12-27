"""Reference original slab and soil geometry for isolated drop tests."""

from pathlib import Path
from pxr import Usd, UsdGeom, UsdShade


def add_workshop_floor(stage):
    from substrate import bind_substrates

    root = "/World/WorkshopFloor"
    UsdGeom.Xform.Define(stage, root)
    source = str(Path(__file__).resolve().parent / "scenes/greenhouse.usda")
    original = Usd.Stage.Open(source)
    for name in (
        "Packing_slab_2_1",
        "Packing_slab_2_2",
        "Packing_slab_1_1",
        "Packing_slab_1_2",
        "Floor___compacted_sandy_loam",
    ):
        original_path = "/Greenhouse/Context/" + name
        instance_path = root + "/" + name
        # Keep sibling material references valid after extracting just a floor component.
        for mesh in Usd.PrimRange(original.GetPrimAtPath(original_path)):
            rel = mesh.GetRelationship("material:binding")
            if not rel or not rel.GetTargets():
                continue
            material_path = rel.GetTargets()[0]
            target = UsdShade.Material.Define(
                stage, root + "/Looks/" + material_path.name
            )
            target.GetPrim().GetReferences().AddReference(source, material_path)
            dest = stage.OverridePrim(
                str(mesh.GetPath()).replace(original_path, instance_path, 1)
            )
            UsdShade.MaterialBindingAPI.Apply(dest).Bind(target)
        stage.OverridePrim(instance_path).GetReferences().AddReference(
            source, original_path
        )
    bind_substrates(stage, root)
