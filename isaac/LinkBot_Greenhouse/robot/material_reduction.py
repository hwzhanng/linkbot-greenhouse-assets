"""Report incipient force ratios at the acquisition sample and across load-cell windows."""

import numpy as np


def load_cell_windows(rows, trace, hz):
    for i, row in enumerate(rows):
        # 'was' is the slip flag before advancing this step. The preceding sample
        # contains the first joint displacement/velocity threshold crossing.
        slipped = np.flatnonzero(trace[:, i, 7])
        row["static_instant"] = row.get("static_instant", row["static"])
        if not len(slipped):
            continue
        last = slipped[0] - 1
        estimates = {}
        for window_ms in (20, 40, 80):
            first = max(0, last - round(hz * window_ms / 1000) + 1)
            data = trace[first : last + 1, i]
            estimates[str(window_ms)] = float(data[:, 4].sum() / data[:, 2].sum())
        row["static"] = estimates["40"]
        row["static_window_ms"] = estimates
    return rows
