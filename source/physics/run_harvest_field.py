"""Run every planting position in bounded batches and preserve per-attempt sensor data."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--batch-size", type=int, default=11)
parser.add_argument("--workers", type=int, default=2)
parser.add_argument("--prefix", default="verified")
args = parser.parse_args()
if not 1 <= args.batch_size <= 22 or args.workers < 1:
    parser.error("batch-size must be 1–22 and workers must be positive")
out = HERE / "results/harvest"
batches = [
    (row, start, min(22, start + args.batch_size - 1))
    for row in range(1, 7)
    for start in range(1, 23, args.batch_size)
]


def run(batch):
    row, start, end = batch
    tag = f"{args.prefix}_R{row:02d}_{start:02d}_{end:02d}"
    command = [
        sys.executable,
        str(HERE / "pick_cluster.py"),
        "--headless",
        "--full-material",
        "--record",
        "--tag",
        tag,
    ]
    for i in range(start, end + 1):
        command.extend(["--plant", f"R{row:02d}-P{i:02d}"])
    folder = out / tag
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "isaac.log").open("w") as log:
        subprocess.run(
            command,
            env={**os.environ, "OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "1"},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print(tag, flush=True)


with ThreadPoolExecutor(max_workers=args.workers) as pool:
    list(pool.map(run, batches))
