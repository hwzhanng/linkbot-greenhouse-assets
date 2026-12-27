"""Build GPU housing colliders on the released CAD surface. Retain native fingertip shapes."""
import argparse
import math
from pathlib import Path
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

def build(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("Use a separate GPU asset")
    stage = Usd.Stage.Open(str(source))
    groups = [p for p in stage.Traverse() if p.GetName() == "ShellContact"]
    cells = 0
    if not groups:
        raise ValueError("No released shell groups")
    for group in groups:
        members = group.GetChildren()
        cells += len(members)
        first = members[0]
        shell = group.GetParent().GetParent().GetChild("Shell")
        if not shell.IsA(UsdGeom.Mesh):
            raise ValueError(str(group.GetPath()))
        mat = UsdShade.MaterialBindingAPI(first).ComputeBoundMaterial("physics")[0]
        UsdShade.MaterialBindingAPI.Apply(shell).Bind(mat, materialPurpose="physics")
        UsdPhysics.CollisionAPI.Apply(shell)
        UsdPhysics.MeshCollisionAPI.Apply(shell).CreateApproximationAttr("sdf")
        shell.AddAppliedSchema("PhysxCollisionAPI")
        shell.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
        for name in ("physxCollision:restOffset", "physxCollision:contactOffset"):
            shell.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(first.GetAttribute(name).Get())
        lo, hi = UsdGeom.Mesh(shell).GetExtentAttr().Get()
        # Aim at 0.5 mm or finer on the authored link; use sparse blocks near the surface.
        resolution = max(96, min(640, math.ceil(max(hi-lo) / 0.0005)))
        shell.CreateAttribute("physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int).Set(resolution)
        shell.CreateAttribute("physxSDFMeshCollision:sdfSubgridResolution", Sdf.ValueTypeNames.Int).Set(6)
        stage.RemovePrim(group.GetPath())
    if not stage.GetRootLayer().Export(str(output)):
        raise OSError(output)
    print(f"{cells} housing cells -> {len(groups)} CAD distance fields", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.source, args.output)
