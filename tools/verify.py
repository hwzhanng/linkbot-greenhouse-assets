"""Verify a full checkout using Python 3.11+ without loading Isaac or Blender."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "isaac" / "LinkBot_Greenhouse"


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        first = f.read(43)
        if first.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Git LFS pointer at {path}. Run git lfs pull")
        f.seek(0)
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def verify_files(base, listing):
    rows = (base / listing).read_text(encoding="utf-8").splitlines()
    for line in rows:
        expected, name = line.split("  ", 1)
        require(digest(base / name) == expected, name)
    return len(rows)


def verify_archives(index, active):
    count = 0
    master = ROOT / "source" / "农业机器人"
    blends = {p.name: digest(p) for p in [*master.glob("*.blend"), *(master / "assets").glob("*.blend")]}
    for path, entry in index.items():
        with ZipFile(ROOT / path) as archive:
            names = [item.filename for item in archive.infolist() if not item.is_dir()]
            require(len(set(names)) == entry["files"] == len(names), path)
            sums = {}
            for name in names:
                parts = PurePosixPath(name)
                require(not parts.is_absolute() and ".." not in parts.parts, name)
                with archive.open(name) as stream:
                    sums[name] = hashlib.file_digest(stream, "sha256").hexdigest()
                if path == active:
                    require(sums[name] == digest(ROOT / "isaac" / name), name)
            for name in sums:
                if PurePosixPath(name).name != "SHA256SUMS":
                    continue
                for line in archive.read(name).decode().splitlines():
                    expected, rel = line.split(None, 1)
                    full = str(PurePosixPath(name).parent / rel.lstrip("*"))
                    require(sums.get(full) == expected, (path, full))
            if path.startswith("source/"):
                actual = {PurePosixPath(n).name: v for n, v in sums.items() if n.endswith(".blend")}
                require(actual == blends, "Blender distribution differs from the working masters")
            count += len(names)
    print(f"{len(index)} archives, {count} members, CRC and embedded manifests OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep", action="store_true", help="Read every member of the original ZIPs")
    args = parser.parse_args()
    count = verify_files(ROOT, "verification/SHA256SUMS")
    print(f"{count} tracked asset and configuration files OK")
    verify_files(NATIVE, "SHA256SUMS")
    verify_files(ROOT / "source/physics", "paper/evidence.sha256")
    for name, sha in load(NATIVE / "robot/asset_manifest.json")["inputs_sha256"].items():
        require(digest(NATIVE / name) == sha, name)
    index = load("verification/archives.json")
    layouts = load("rsi/layouts.json")
    for name, item in index.items():
        require((ROOT / name).stat().st_size == item["size"] and digest(ROOT / name) == item["sha256"], name)
    require(index[layouts["archive"]]["sha256"] == layouts["sha256"], "Live archive hash")
    scenes = NATIVE / "physics/scenes"
    orders = load("rsi/config/rsi_bench/orders.json")
    require(digest(scenes / "sorting.usdc") == orders["sorting_sha256"], "Sorting table")
    require([s["id"] for s in layouts["layouts"]] == [o["id"] for o in orders["orders"]], "Orders")
    for s in layouts["layouts"]:
        require((NATIVE / s["layer"]).is_file(), s["id"])
    plants = list(scenes.glob("hand_contact_*/R??-P??.usdc"))
    with (ROOT / "source/physics/results/hand_contact/fruit_contacts.csv").open(encoding="utf-8") as f:
        fruit = {x["fruit_id"] for x in csv.DictReader(f)}
    require((len(plants), len(fruit), len(orders["orders"])) == (132, 3028, 10), "Incorrect population")
    print("Active USD, 132 plant layers, 3,028 contact records and 10 station setups OK")
    if args.deep:
        verify_archives(index, layouts["archive"])


if __name__ == "__main__":
    main()
