"""Keep axial load zero after separation while retaining the raw anchor-distance channel."""

from pathlib import Path
import sys
import numpy as np


def normalize(file):
    p = Path(file)
    with np.load(p) as original:
        if "stem_gap_equivalent_N" in original:
            return
        data = {n: original[n] for n in original.files}
    raw = data["stem"].copy()
    data["stem_gap_equivalent_N"] = raw[:, 1].copy()
    raw[~raw[:, 2].astype(bool), 1] = 0.0
    data["stem"] = raw
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(p)


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        normalize(filename)
