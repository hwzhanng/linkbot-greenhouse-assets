"""Reference the greenhouse floor meshes when simulating the isolated packing station."""

from pathlib import Path
from pxr import UsdGeom


def add_workshop_floor(stage):
    root = "/World/WorkshopFloor"
    UsdGeom.Xform.Define(stage, root)
    source = str(Path(__file__).resolve().parent / "scenes/greenhouse.usda")
    for name in (
        "Packing_slab_2_1",
        "Packing_slab_2_2",
        "Packing_slab_1_1",
        "Packing_slab_1_2",
        "Floor___compacted_sandy_loam",
    ):
        stage.OverridePrim(root + "/" + name).GetReferences().AddReference(
            source, "/Greenhouse/Context/" + name
        )
