"""Package the corrected runtime and numerical evidence; hash every delivered file."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
PREFIX = "LinkBot_Greenhouse"
OUT = HERE.parent / "LinkBot_Greenhouse_Physics_Validated.zip"


def files():
    result = set()
    for name in (
        "run.sh",
        "ACCEPTANCE.md",
        "verify_results.py",
        "pack_release.py",
        "read_materials.py",
        "check_dependencies.py",
        "rebuild.py",
        "build_support.py",
        "build_mast.py",
        "audit_population.py",
    ):
        result.add(HERE / name)
    result.update(HERE.glob("test_*.py"))
    for tree in (
        "rebuilt",
        "licenses",
        "physics/scenes",
        "physics/build",
        "physics/results/harvest/camera",
        "results",
    ):
        result.update(
            p
            for p in (HERE / tree).rglob("*")
            if p.is_file() and p.suffix not in (".pyc", ".mp4")
        )
    for name in (
        "robot/LinkBot_Tomato.usdc",
        "robot/base_support.usdc",
        "robot/free_robot.usda",
        "robot/compliant_mast.usda",
        "robot/standalone.usda",
        "robot/fixture_mount.json",
        "robot/parameters.json",
        "robot/asset_manifest.json",
        "physics/fruit_elasticity.json",
        "physics/harvest_parameters.json",
        "physics/canopy_parameters.json",
        "physics/parameters.json",
        "physics/paper/physics_sources.bib",
    ):
        result.add(HERE / name)
    # These modules back the public native entry points and their arena, control and load fixtures.
    for p in (HERE / "robot").glob("*.py"):
        if p.stem not in {
            "film",
            "report",
            "tomato_report",
            "bundle",
            "certify",
            "population",
            "portable_check",
            "fruit_release",
            "product",
            "si_export",
            "provenance",
        }:
            result.add(p)
    for name in (
        "canopy_fracture",
        "check_ground",
        "check_hand_contact",
        "check_stem",
        "crop_recontact",
        "crop_vision",
        "fruit_contact",
        "fruit_history",
        "hand_greenhouse",
        "harvest_context",
        "soft_fruit",
        "stem_response",
        "substrate",
        "workshop_floor",
        "fruit_elasticity",
    ):
        result.add(HERE / "physics" / (name + ".py"))
    return sorted(result)


def make(output):
    if (
        not (HERE / "results/acceptance.json").is_file()
        or "FIELD_RESULTS" in (HERE / "ACCEPTANCE.md").read_text()
    ):
        raise ValueError(
            "Complete and verify the native runs and acceptance report first."
        )
    output = output.resolve()
    tmp = output.with_suffix(".zip.tmp")
    hashes = {}
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=2) as dest:
        for path in files():
            rel = path.relative_to(HERE).as_posix()
            data = path.read_bytes()
            hashes[rel] = hashlib.sha256(data).hexdigest()
            entry = ZipInfo.from_file(path, f"{PREFIX}/{rel}")
            dest.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=2)
        listing = "".join(f"{value}  {name}\n" for name, value in hashes.items())
        dest.writestr(f"{PREFIX}/SHA256SUMS", listing)
    with ZipFile(tmp) as z:
        assert len(z.namelist()) == len(hashes) + 1
        for rel, value in hashes.items():
            h = hashlib.sha256()
            with z.open(f"{PREFIX}/{rel}") as source:
                while block := source.read(4 << 20):
                    h.update(block)
            if h.hexdigest() != value:
                raise ValueError(f"Archive checksum failed for {rel}")
    os.replace(tmp, output)
    with output.open("rb") as f:
        outer = hashlib.file_digest(f, "sha256").hexdigest()
    output.with_suffix(".sha256").write_text(f"{outer}  {output.name}\n")
    print(
        json.dumps(
            dict(
                files=len(hashes), compressed_bytes=output.stat().st_size, sha256=outer
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=OUT)
    make(p.parse_args().output)
