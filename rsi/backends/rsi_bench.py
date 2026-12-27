"""Commission the two real simulated workcells and present the same RSI station API."""

import base64
import hashlib
from collections import Counter

import numpy as np

from backends.linkbot_survey import LinkBotSurvey
from backends.sorting_station import SortingStation
from module.rsi.benchmark.orders import (
    CELLS,
    HZ,
    RESETS,
    WAYPOINTS,
    harvest,
    initial_inventory,
    seed,
    signature,
)
from module.rsi.benchmark.receipts import home, record
from module.rsi.v21.planning.geometry import ARM_RADII, Arm, attitude
from module.rsi.v21.planning.pedestal import clearance
from module.rsi.v21.planning.refine import inverse
from module.sim.linkbot import PICK_TASK
from module.skills.tomato_pick.sides import palm


def commission(asset, sha, order):
    if harvest(order):
        sim = LinkBotSurvey(asset, "warp", sha, stations=CELLS)
        info = sim.reset(PICK_TASK, seed(order))
        # The established commissioning exposure advances one SDK interval.
        sim.scan_zone(sim.plant, min_ripeness=0.0, max_results=40)
    else:
        sim = SortingStation(asset, "warp", sha)
        info = sim.commission(order)
    frame = sim.capture_rgbd()
    raw = sim.evaluate_oracle()
    if info["station"] != order["station"] or info["sdk_hz"] != HZ or sim.scene.protective_stop:
        raise RuntimeError("unexpected station or clock")
    if harvest(order):
        if raw["metrics"]["initial_state_signature"] != RESETS[str(seed(order))]["initial"]:
            raise RuntimeError("commissioned harvest state changed")
        pos = raw["replay_fruit_centers"]
    else:
        pos = {k: f["start"] for k, f in raw["fruit"].items()}
    return sim, info, frame, pos


def markings(sim, order, frame, pos):
    ref = dict(frame_id=frame["frame_id"])
    if not harvest(order):
        return ref
    case = RESETS[str(seed(order))]
    kind = order["type"]
    if kind == "quota":
        ref["box_xyxy"] = case["region"]
    if kind in ("reserve", "marked"):
        key = (
            case["targets"]["specified"][0]
            if kind == "marked"
            else "F_" + sim.plant.replace("-", "_") + "_" + order["protect"]
        )
        point = sim.world_to_pixel(frame["frame_id"], pos[key])
        if not point["in_frame"]:
            raise ValueError("marker outside camera")
        radius = frame["calibration"]["fx"] * sim.width_mm[key] / 2000 / point["depth_m"]
        ref["circles" if kind == "marked" else "protected"] = [
            list(map(round, [*point["pixel_uv"], radius]))
        ]
    # Business rows in the fixed front image. No per-fruit identities are exposed.
    if kind in ("reserve", "stratified"):
        ref["regions"] = {"upper": [0, 0, 639, 258]}
        if kind == "stratified":
            ref["regions"]["lower"] = [0, 272, 639, 511]
    return ref


def reachable(sim, order, pos):
    """Source, approach, deposit and retreat IK with one arm per transfer. No actions."""
    points = []
    for a, b in WAYPOINTS[order["id"]]:
        a = pos[a] if isinstance(a, str) else a
        points.extend(
            [a, [*a[:2], a[2] + 0.13], b, [*b[:2], b[2] + (0.155 if harvest(order) else 0.13)]]
        )
    goals = np.array(points)
    transfers = [{} for _ in range(len(points) // 4)]
    for side in ("left", "right"):
        st = sim.read_robot_sensors(side)
        api = dict(arm_fk=sim.arm_fk, arm_jacobian=sim.arm_jacobian)
        kin = Arm.from_sdk(api, st, side)
        limits = np.array([st["arm"][k + "_rad"] for k in ("lower", "upper")])
        tip = np.array(
            palm(
                sim.get_task_context()["hand_calibration"]["reference_contact_center_palm_m"], side
            )
        )
        n = 64
        starts = np.random.default_rng(20261216).uniform(*limits, (n, 7))
        starts[0] = st["arm"]["joint_positions_rad"]
        q, err = inverse(
            kin,
            limits,
            np.tile(starts, (len(points), 1)),
            np.repeat(goals, n, axis=0),
            np.tile(tip, (len(points) * n, 1)),
            steps=45,
        )
        _, w, links = kin.forward(q, links=True)
        ok = (err < 0.002) & (clearance(kin, links, ARM_RADII).min(1) > 0.010)
        if not harvest(order):
            ok &= (w[:, 2] > np.repeat(goals[:, 2], n) + 0.075) & (
                np.min(links[:, :, 2] - ARM_RADII, 1) > 0.937
            )
        for j, target in enumerate(transfers):
            deviations = []
            for i in range(4 * j, 4 * j + 4):
                candidates = np.where(ok[i * n : (i + 1) * n])[0] + i * n
                if not len(candidates):
                    break
                joints = q[candidates[err[candidates].argmin()]]
                fk = sim.arm_fk(side=side, joint_positions_rad=joints.tolist())["wrist_pose"]
                deviations.append(
                    float(np.linalg.norm(fk["position_m"] + attitude(fk) @ tip - goals[i]))
                )
            if len(deviations) == 4 and max(deviations) < 0.002:
                target[side] = round(1000 * max(deviations), 4)
    return transfers


def check(root, order, sim, info, frame, pos, version):
    folder = home(root) / "scenes" / order["id"]
    folder.mkdir(exist_ok=True, parents=True)
    ref = markings(sim, order, frame, pos)
    data = sim.export_observations(frame["frame_id"])[0]
    fraction = float(np.isfinite(sim.frames[frame["frame_id"]][2]).mean())
    if fraction <= 0:
        raise ValueError("missing depth")
    images = {}
    for channel in ("rgb", "depth_mm"):
        content = base64.b64decode(data[channel])
        images[channel] = hashlib.sha256(content).hexdigest()
        (folder / (channel + ".png")).write_bytes(content)
    reaches = reachable(sim, order, pos)
    stats = (
        Counter(sim.maturity.values())
        if harvest(order)
        else Counter(initial_inventory(order).values())
    )
    receipt = dict(
        id=order["id"],
        order=signature(order),
        runtime=version,
        frame=images,
        calibration=frame["calibration"],
        depth_fraction=round(fraction, 4),
        reference=ref,
        hz=info["physics_hz"],
        physics=info,
        inventory=dict(stats),
        transfers=reaches,
        reachable=all(reaches),
    )
    record(folder / "scene.json", receipt)
    return dict(id=order["id"], reachable=all(reaches), transfers=reaches, inventory=stats)
