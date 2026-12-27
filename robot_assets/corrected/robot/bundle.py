"""Package the robot and the local reproducibility data with per-file checksums."""

import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

D = Path(__file__).resolve().parent
A = D.parent
C = Path(os.environ.get("LINKBOT_CROP", "/home/descfly/linkagent/physics")).resolve()


def add(arc, mapping, prefix, root, paths):
    for p in sorted(set(paths)):
        if p.is_file():
            name = str(Path(prefix) / p.relative_to(root))
            if name in mapping:
                continue
            data = p.read_bytes()
            mapping[name] = hashlib.sha256(data).hexdigest()
            info = ZipInfo(name, date_time=(2026, 11, 23, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if p.suffix == ".sh" else 0o100644) << 16
            arc.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=3)


def package(full):
    name = "LinkBot_Isaac_reproduction.zip" if full else "LinkBot_LKLS73_L20.zip"
    destination = A / name
    temp = destination.with_suffix(".partial.zip")
    entries = {}
    if full:
        required = [
            D / "results" / sub / name
            for sub in ("finite", "product")
            for name in (
                "metrics.json",
                "crop480_rtx.mp4",
                "crop960_rtx.mp4",
                "greenhouse_robot.mp4",
                "crop480_contacts.csv",
                "crop960_contacts.csv",
                "control480.npz",
                "control960.npz",
            )
        ]
        required.extend(
            [
                D / "results/cradle/crop960_rtx.mp4",
                D / "results/cradle/crop960.json",
                D / "results/guarded/crop960.json",
                D / "results/tracked/crop960_rtx.mp4",
                D / "results/finite/harvest_review.mp4",
            ]
        )
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError(missing)
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=3, allowZip64=True) as arc:
        basics = [
            D / p
            for p in [
                "asset_manifest.json",
                "standalone.usda",
                "LinkBot_Tomato.usdc",
                "fruit_equivalence.json",
                "si_equivalence.json",
                "parameters.json",
                "parameter_changes.csv",
                "robot.py",
                "greenhouse_robot.py",
                "README.md",
                "ACCEPTANCE.md",
                "results/finite/metrics.json",
                "results/finite/release_checks.json",
                "results/finite/native_probe.json",
                "results/finite/portable_smoke.json",
                "results/finite/fruit_individuals.csv",
                "results/finite/fruit_population.json",
                "results/greenhouse_subsystems/stem_calibration.json",
                "results/greenhouse_subsystems/drop.json",
                "results/greenhouse_subsystems/canopy_240hz_cpu_all.json",
                "CAD_CONTACT.md",
            ]
        ]
        missing = [str(p) for p in basics if not p.is_file()]
        if missing:
            raise FileNotFoundError(missing)
        add(arc, entries, "robot_assets", A, basics)
        add(arc, entries, "robot_assets", A, (A / "upstream").rglob("LICENSE"))
        if full:
            files = [
                D / n
                for n in (
                    "LinkBot_SI.usdc",
                    "LinkBot.usdc",
                    "finite_tip.usdc",
                    "precision.usda",
                    "cad_housings.usdc",
                    "linkbot.usda",
                    "segmented.usdc",
                    "robot.usda",
                    "robot.usdc",
                    "tip_exterior.usdc",
                    "digit_skin.usdc",
                )
            ]
            files += [
                A / "rebuilt" / n for n in ("shells.usdc", "convex_geometry.usdc")
            ]
            files += list(D.glob("*.py")) + [
                D / n
                for n in ("run.sh", "tour.sh", "neutral.json", "housing_repairs.json")
            ]
            files += [
                A / p
                for p in (
                    "build_surfaces.py",
                    "requirements-surfaces.txt",
                    "PHYSICS_REBUILD_PLAN.md",
                    "rebuilt/inventory.json",
                    "rebuilt/surface_geometry.usdc",
                )
            ]
            files += list((A / ".work").glob("*.npz"))
            inv = json.loads((A / "rebuilt/inventory.json").read_text())
            files += [A / "upstream" / r["file"] for r in inv["links"]]
            for source in [
                "linkbot_bimanual_sdk_description.urdf",
                "left_g20_motion_calibration_20260726.yaml",
                "linkbot_physical_prior_v1.json",
            ]:
                files += list((A / "upstream").rglob(source))
            for sub in [
                "product",
                "interface",
                "finite",
                "tactile",
                "guarded",
                "cradle",
                "tracked",
                "precision",
                "delivery",
                "lateral",
            ]:
                files += [
                    p
                    for p in (D / "results" / sub).glob("*")
                    if p.suffix in (".json", ".npz", ".csv", ".mp4", ".jpg")
                    and ".partial." not in p.name
                ]
            files += [D / "results/superseded_trials.json"]
            files += list((D / "results").glob("contact_*hz.*"))
            for sub, globs in {
                "final": ["crop960_divergence.json", "material*.json"],
                "crown": ["material*.json"],
                "acceptance": ["geometry.json"],
                "qualified": [
                    "material1920.json",
                    "material3840.json",
                    "crop480.json",
                    "crop960.json",
                ],
                "underleaf960": ["*divergence.json"],
                "quasi": ["material*.json"],
                "reflected_high": ["crop960.json"],
                "slip": ["*.mp4", "crop480.json"],
                "release": ["*.mp4", "crop960.json"],
            }.items():
                for g in globs:
                    files += list((D / "results" / sub).glob(g))
            add(arc, entries, "robot_assets", A, files)
            files = (
                list(C.glob("*.py"))
                + list(C.glob("*.json"))
                + list((C / "paper").glob("*"))
                + list((C / "build").glob("*"))
                + list((C / "scenes").rglob("*"))
            )
            files += list((C / "results/harvest/camera").glob("R02-P03_v0.*"))
            files += [C / "results/greenhouse_isaac_sim_tour.mp4"]
            files += list((C / "results/hand_contact").glob("*"))
            files += list((C / "results/harvest").glob("*.json"))
            files += [
                C / p
                for p in (
                    "PARAMETERS.md",
                    "results/harvest/README.md",
                    "results/harvest/release/canopy_240hz_cpu_all.json",
                    "results/harvest/floor/drop.json",
                    "results/harvest/floor/drop.npz",
                )
            ]
            add(arc, entries, "physics", C, files)
            deps = json.loads(
                (D / "results/finite/greenhouse_dependencies.json").read_text()
            )
            for scene, dep in deps.items():
                assert not dep["unresolved"], (scene, dep["unresolved"])
                for filename in dep["layers"] + dep["assets"]:
                    assert "physics/" + filename in entries, (scene, filename)

        arc.writestr(
            "SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(entries.items()))
        )
    with ZipFile(temp) as arc:
        assert arc.testzip() is None
        for n, h in entries.items():
            assert hashlib.sha256(arc.read(n)).hexdigest() == h, n
    temp.replace(destination)
    return dict(
        file=name,
        bytes=destination.stat().st_size,
        files=len(entries),
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    packages = [package(False), package(True)]
    (A / "LinkBot_delivery.sha256").write_text(
        "".join(f"{p['sha256']}  {p['file']}\n" for p in packages)
    )
    print(json.dumps(packages, indent=2))
