"""Solve two-finger approach and twist from a recorded Isaac RGB-D observation."""

import json
import os
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from pxr import Usd, UsdGeom as G


def plan(b):
    from PIL import Image
    from crop_vision import detect

    site = np.array([-2.15, -4.53, 0.946])
    cam = b.CROP / "results/harvest/camera/R02-P03_v0"
    with np.load(str(cam) + ".npz") as c:
        ds = detect(
            np.array(Image.open(str(cam) + ".jpg")),
            c["depth"],
            c["camera_to_world"],
            float(c["focal_px"]),
            site,
        )
    # Seed pixel chosen in the occluded red tomato of the recorded aisle image.
    proposal = min(ds, key=lambda d: np.linalg.norm(np.subtract(d["uv"], [220, 42])))
    target = np.array(proposal["center"])
    radius = proposal["radius"]
    inv = json.loads((b.HERE.parent / "rebuilt/inventory.json").read_text())
    jmap = inv["source_joint_map"]
    zero = {r["name"]: np.array(r["pose"]) for r in inv["links"]}
    robot = Usd.Stage.Open(b.ASSET)
    tip = {}
    for n, p in b.D["pads"].items():
        geo = G.Mesh(robot.GetPrimAtPath("/Robot/" + n + "/Shell"))
        v = np.array(geo.GetPointsAttr().Get())
        normal = np.array(p["normal"])
        length = np.array(p["length"])
        width = np.array(p["width"])
        u, w = v @ length, v @ width
        inside = (
            (u > np.quantile(u, 0.55))
            & (u < np.quantile(u, 0.85))
            & (abs(w - np.median(w)) < 0.004)
        )
        near = v[inside]
        front = near[(near @ normal) > np.quantile(near @ normal, 0.8)]
        tip[n] = (front.mean(0), normal)
    names = [n for n, j in b.J.items() if n[0] == "R" or n.startswith("right_hand_")]
    active = [n for n in names if not b.J[n]["mimic"]]
    qhome = {n: b.J[n]["home_rad"] for n in active}
    for digit in ("middle", "ring", "little"):
        qhome["right_hand_" + digit + "_joint1"] = 0.12
        qhome["right_hand_" + digit + "_joint2"] = 0.15
        qhome["right_hand_" + digit + "_joint0"] = 0.0
    wrist = "right_hand_base_link"
    links = [v for v in jmap.items() if v[1]["child"].startswith(("R", "right_hand_"))]
    links.sort(key=lambda item: depth(item[1]["child"], jmap))
    frames = {k: np.linalg.inv(zero[j["parent"]]) @ zero[j["child"]] for k, j in links}
    axes = {k: np.fromstring(j["axis"] or "0 0 0", sep=" ") for k, j in links}

    def fk(q):
        world = {"base_link": np.eye(4)}
        for n, j in links:
            loc = frames[n]
            if j["type"] == "revolute":
                mm = j["mimic"]
                v = (
                    q[mm["joint"]] * float(mm["multiplier"]) + float(mm["offset"])
                    if mm
                    else q[n]
                )
                loc = loc.copy()
                loc[:3, :3] = loc[:3, :3] @ R.from_rotvec(axes[n] * v).as_matrix()
            world[j["child"]] = world[j["parent"]] @ loc
        return world

    fingers = [n for n in active if "_thumb_" in n or "_index_" in n]
    padnames = ["right_hand_thumb_link4", "right_hand_index_link3"]

    def points(q):
        ws = fk(q)
        wi = np.linalg.inv(ws[wrist])
        out = []
        for n in padnames:
            h = wi @ ws[n]
            pt, norm = tip[n]
            out.append((h[:3, :3] @ pt + h[:3, 3], h[:3, :3] @ norm))
        return out

    def bounds(keys):
        return (
            [b.J[k]["lower_rad"] + 1.0e-6 for k in keys],
            [b.J[k]["upper_rad"] - 1.0e-6 for k in keys],
        )

    approach = os.environ.get("LINKBOT_APPROACH", "surveyed")
    cradle = approach == "cradle"
    under = approach in ("underleaf", "lateral", "cradle")
    lateral = approach in ("lateral", "cradle")
    lo, hi = map(np.array, bounds(fingers))
    for i, n in enumerate(fingers):
        if lateral:
            if "thumb_joint0" in n:
                lo[i], hi[i] = 0.38, 0.86
            if "thumb_joint1" in n:
                lo[i], hi[i] = -0.88, -0.24
            if "index_joint0" in n:
                lo[i], hi[i] = -0.12, 0.14
        if under:
            continue
        if n == "right_hand_index_joint0":
            lo[i], hi[i] = -0.14, -0.02
        if "thumb" in n:
            lo[i] = max(lo[i], qhome[n] - 0.35)
            hi[i] = min(hi[i], qhome[n] + 0.35)
    seed = np.clip(
        [
            qhome[n] if "thumb" in n else 0.55 if "joint0" not in n else 0.0
            for n in fingers
        ],
        lo,
        hi,
    )

    def hand_objective(x):
        q = {**qhome, **dict(zip(fingers, x))}
        (p1, n1), (p2, n2) = points(q)
        if under:
            delta = p2 - p1
            span = np.linalg.norm(delta)
            line = delta / max(span, 1.0e-8)
            return np.r_[
                (span - 2 * radius) * 160,
                0.5 * (n1 - line),
                0.5 * (n2 + line),
                0.07 * (x - seed),
            ]
        return np.r_[
            (p1 + radius * n1 - p2 - radius * n2) * 80,
            (n1 + n2) * 0.55,
            (x - seed) * 0.095,
        ]

    fit = least_squares(hand_objective, seed, bounds=(lo, hi), max_nfev=120)
    grip = {**qhome, **dict(zip(fingers, fit.x))}
    (p1, n1), (p2, n2) = points(grip)
    ctr = (p1 + radius * n1 + p2 + radius * n2) * 0.5
    if under:
        ctr = (p1 + p2) / 2
    op = grip.copy()
    for n in fingers:
        if "index" in n and n.endswith(("joint1", "joint2")):
            op[n] = max(b.J[n]["lower_rad"], grip[n] - 0.32)
    close = grip.copy()
    for n in fingers:
        if (
            "thumb" in n
            and n.endswith(("joint2", "joint3"))
            or "index" in n
            and n.endswith(("joint1", "joint2"))
        ):
            close[n] = min(
                b.J[n]["upper_rad"], grip[n] + (0.065 if "thumb" in n else 0.16)
            )
    if cradle:
        # Fit two supporting fingers around the camera sphere in the palm frame.
        # Their actuators retain the same effort and travel limits as the stock hand.
        for digit in ("middle", "ring"):
            keys = [name for name in active if f"_{digit}_" in name]
            pad = "right_hand_" + digit + "_link3"
            position, normal = tip[pad]
            start = np.array([op[k] for k in keys])
            low, high = bounds(keys)

            def surface_error(x):
                chain = fk({**grip, **dict(zip(keys, x))})
                h = np.linalg.solve(chain[wrist], chain[pad])
                pt = h[:3, :3] @ position + h[:3, 3]
                outward = h[:3, :3] @ normal
                return np.r_[
                    (pt + (radius - 0.002) * outward - ctr) * 90, 0.025 * (x - start)
                ]

            fitted = least_squares(
                surface_error, np.clip(start, low, high), bounds=(low, high)
            ).x
            grip.update(dict(zip(keys, start + 0.75 * (fitted - start))))
            close.update(dict(zip(keys, fitted)))
        for key in fingers:
            if key.endswith(("joint2", "joint3")):
                close[key] = min(b.J[key]["upper_rad"], close[key] + 0.10)
    # Palm points along the aisle approach, palm-facing +x local points down.
    arm = active[:7]
    base = target + np.array([0.71, 0.22, 1.245 - target[2]])
    mount = np.eye(3)
    # palm +Z along -world X, +X across the fruit and +Y upwards.
    orient = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    seedarm = np.array([-1.2, -0.18, 0.1, 0.7, 0.1, -0.3, 0.0])

    def solve(center, rotz, q):
        rot = R.from_euler("z", rotz).as_matrix() @ orient
        goal = mount.T @ (center - base) - rot @ ctr

        def objective(x):
            h = fk({**qhome, **dict(zip(arm, x))})[wrist]
            return np.r_[
                (h[:3, 3] - goal) * 9,
                R.from_matrix(rot.T @ h[:3, :3]).as_rotvec(),
                0.012 * (x - q),
            ]

        return least_squares(objective, q, bounds=bounds(arm), max_nfev=110).x

    way = []
    q = seedarm
    for t, offset, rz, hand in [
        (0, [0.16, 0, 0.19], 0, op),
        (0.4, [0.16, 0, 0.19], 0, op),
        (0.95, [0.075, 0, 0.10], 0, op),
        (1.45, [0.012, 0, 0.015], 0, op),
        (1.85, [0, 0, 0], 0, grip),
        (2.45, [0, 0, 0], 0, close),
        (2.95, [0, 0, 0], 0, close),
        (3.65, [0.020, 0, -0.020], 0.70, close),
        (4.50, [0.090, 0, -0.050], 1.02, close),
        (5.12, [0.17, 0, -0.055], 0.72, close),
        (5.58, [0.17, 0, -0.055], 0.72, op),
    ]:
        if under and t < 1.85:
            offset = [offset[0], offset[1], offset[2] * (0.30 if lateral else -0.78)]
        q = solve(target + mount @ offset, rz, q)
        way.append((t, {**hand, **dict(zip(arm, q))}))
    # Mount placement is chosen once from surveyed plant clearance. The target
    # remains the RGB-D fit. The whole trajectory is subsequently force-driven.
    with np.load(b.CROP / "build/canopy_contact_bounds.npz") as data:
        keep = np.array(["R02_P03" in k for k in data["keys"]])
        boxes = data["ranges"][keep]
        organs = data["keys"][keep]
    target_box = np.argmin(
        [
            np.linalg.norm((lo + hi) * 0.5 - target) if k.startswith("F_") else np.inf
            for k, (lo, hi) in zip(organs, boxes)
        ]
    )
    samples = []
    for _, q in way[:6]:
        ws = fk(q)
        cloud = []
        for n, H in ws.items():
            if (
                n == "base_link"
                or n.endswith("8_Link")
                or n not in b.D["physical_parts"]
                or b.D["physical_parts"][n]["mass_kg"] == 0
            ):
                continue
            o = b.D["physical_parts"][n]["owner"]
            path = "/Robot/" + o + ("/" + n if o != n else "") + "/Shell"
            mesh = G.Mesh(robot.GetPrimAtPath(path))
            if not mesh:
                continue
            vv = np.array(mesh.GetPointsAttr().Get())
            vv = vv[:: max(1, len(vv) // 64)]
            cloud.extend(vv @ H[:3, :3].T + H[:3, 3] + base - target)
        samples.append(np.array(cloud))
    choices = []
    for angle in range(0, 360, 5):
        rr = R.from_euler("z", angle, degrees=True).as_matrix()
        counts = []
        for j, cloud in enumerate(samples):
            points = cloud @ rr.T + target
            bm = boxes if j < 3 else boxes[[not k.startswith("F_") for k in organs]]
            if under and j >= 3:
                bm = np.delete(boxes, target_box, axis=0)
            # Test the bounding boxes individually. Fruit ID is used only in scoring after contact.
            counts.append(
                sum(
                    np.count_nonzero(
                        ((points > lo - 0.003) & (points < hi + 0.003)).all(1)
                    )
                    for lo, hi in bm
                )
            )
        choices.append((counts[0], counts[2], sum(counts[3:]), angle))
    choice = min(choices)
    angle = choice[-1]
    base = target + R.from_euler("z", angle, degrees=True).apply(base - target)
    return dict(
        approach=approach,
        opposing_span_error_mm=float(1000 * (np.linalg.norm(p2 - p1) - 2 * radius)),
        proposal=proposal,
        base=base.tolist(),
        mount_yaw_deg=float(angle),
        mount_screen=list(map(int, choice[:3])),
        contact_center_palm=ctr.tolist(),
        thumb_normal_palm=n1.tolist(),
        nominal_contact_residual_mm=float(
            np.linalg.norm((p1 + radius * n1) - (p2 + radius * n2)) * 1000
        ),
        waypoints=way,
    )


def depth(link, jmap):
    parents = {j["child"]: j["parent"] for j in jmap.values()}
    d = 0
    while link in parents:
        link = parents[link]
        d += 1
    return d
