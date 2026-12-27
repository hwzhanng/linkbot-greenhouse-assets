"""Quantify target support and travel through the withdrawal before the hand opens."""

import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def assess(path):
    path = Path(path)
    summary = json.loads(path.read_text())
    motion = json.loads(path.with_name("motion.json").read_text())
    with np.load(path.with_suffix(".npz")) as a:
        t = a["t"]
        poses = a["poses"][:, list(a["links"]).index("right_hand_base_link")]
        f = a["Fruit"][
            :,
            list(a["Fruit_paths"]).index(
                "/World/Crop/Context/SimFruit/" + summary["target"]
            ),
            :3,
        ]
    # Use the held interval ending just before the commanded opening at 5.12 s.
    start = int(np.searchsorted(t, 3.65))
    end = int(np.flatnonzero(t <= 5.12)[-1])
    win = (t >= 4.90) & (t <= 5.12)
    local = Rotation.from_quat(poses[:, 3:]).inv().apply(f - poses[:, :3])
    center = np.asarray(motion["contact_center_palm"])
    radius = summary["measured_detection"]["radius"]
    relative_error = np.linalg.norm(local - center, axis=1)
    travel = poses[end, :3] - poses[start, :3]
    direction = travel / max(np.linalg.norm(travel), 1e-12)
    fruit_travel = float((f[end] - f[start]) @ direction)
    steps = set()
    with path.with_name(path.stem + "_contacts.csv").open() as csvfile:
        for r in csv.DictReader(csvfile):
            if (
                r["organ"] == summary["target"]
                and r["link"].startswith("right_hand")
                and float(r["normal_N"]) > 0.05
            ):
                frame = int(r["step"])
                if 4.9 <= frame / summary["hz"] <= 5.12:
                    steps.add(frame)
    support_s = len(steps) / summary["hz"]
    det = summary["detached_at_s"]
    held = bool(
        det is not None
        and det <= 5.12
        and fruit_travel >= 0.05
        and np.quantile(relative_error[win], 0.95) <= radius
        and support_s >= 0.10
    )
    return dict(
        detached_before_open=bool(det is not None and det <= 5.12),
        wrist_withdrawal_m=float(np.linalg.norm(travel)),
        fruit_withdrawal_projection_m=fruit_travel,
        target_support_s_in_last_0p22s=support_s,
        target_to_grasp_center_p95_m_in_last_0p22s=float(
            np.quantile(relative_error[win], 0.95)
        ),
        observed_radius_m=radius,
        held_through_withdrawal=held,
    )
