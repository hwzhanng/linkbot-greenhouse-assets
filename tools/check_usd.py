"""Check all greenhouse, robot and component layers with OpenUSD. No simulator needed."""
import json
from pathlib import Path
from pxr import Sdf, Usd, UsdUtils

ROOT = Path(__file__).resolve().parents[1]
TREES = ["isaac/LinkBot_Greenhouse", "source/physics", "robot_assets/corrected",
         "robot_assets/dynamic", "robot_assets/mass70", "robot_assets/rebuilt"]


def main():
    report = {"openusd": ".".join(map(str, Usd.GetVersion())), "trees": {}}
    for name in TREES:
        root = ROOT / name
        # Earlier LinkBot variants reference sibling rebuilt/ shell and collision layers.
        package = root.parent if name in {"robot_assets/dynamic", "robot_assets/mass70"} else root
        paths = {p for p in root.rglob("*") if p.suffix in {".usd", ".usda", ".usdc"}}
        if not paths:
            raise ValueError("No USD files found in " + name)
        entries = [p for p in paths if p.suffix == ".usda"]
        seen = set()
        edges = {}
        resources = set()
        for file in [*sorted(entries), *sorted(paths - set(entries))]:
            if file in seen and file not in entries:
                continue
            if not Sdf.Layer.FindOrOpen(str(file)):
                raise ValueError("Not a valid USD layer: " + str(file))
            layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(file)))
            real = {Path(layer.realPath).resolve() for layer in layers if layer.realPath}
            texture_files = {Path(p).resolve() for p in assets}
            bad = [str(p) for p in real | texture_files if not p.is_relative_to(package) or not p.is_file()]
            if unresolved or bad or file not in real:
                raise ValueError((file, list(map(str, unresolved)), bad))
            seen.update(real)
            resources.update(texture_files)
            edges[file.relative_to(root).as_posix()] = dict(layers=len(real), assets=len(texture_files))
        if paths - seen:
            raise ValueError("Unchecked layers: " + str(paths - seen))
        report["trees"][name] = dict(layers=len(paths), external_files=len(resources),
                                     unresolved=[], outside=[],
                                     sibling_layers=sorted(p.relative_to(ROOT).as_posix() for p in seen - paths),
                                     entries=edges)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
