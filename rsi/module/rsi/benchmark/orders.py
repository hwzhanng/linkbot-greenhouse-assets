"""Frozen orders and calibration. The guest gets operations, never the inventory or solutions."""

import json

from module.rsi.v2.plan import CONFIG, digest

BASE = CONFIG / "rsi_bench"
SPEC = json.loads((BASE / "orders.json").read_text())
ORDERS = {r["id"]: r for r in SPEC["orders"]}
CELLS = json.loads((CONFIG / "continuous_stations.json").read_text())
RESETS = json.loads((CONFIG / "continuous_cases.json").read_text())["cases"]
GRADES = {code: group for group, codes in SPEC["grades"].items() for code in codes}
WAYPOINTS = json.loads((BASE / "waypoints.json").read_text())
HZ = SPEC["sensor_hz"]
HOLD = round(HZ * SPEC["settle_s"])
# Interior work surfaces in metres, in the local TS-01 stage (x0,y0,x1,y1,floor).
SURFACES = {
    "infeed": (-1.023, -0.355, -0.569, 0.355, 0.946),
    "rollers": (-0.58, -0.279, -0.292, 0.279, 0.945),
    "mat": (-0.290, -0.326, 0.360, 0.266, 0.934),
    "G1": (0.424, -0.386, 1.018, -0.148, 0.932),
    "G2": (0.424, -0.119, 1.018, 0.119, 0.946),
    "G3": (0.424, 0.148, 1.018, 0.386, 0.960),
}
DOCKS = {
    "TS-01/A": dict(
        base=[-0.420, -0.560, 1.245], yaw=-90, eye=[-0.455, -0.49, 2.085], site=[-0.455, 0, 0.965]
    ),
    "TS-01/B": dict(
        base=[0.360, -0.540, 1.245], yaw=-90, eye=[0.515, -0.49, 2.085], site=[0.515, 0, 0.965]
    ),
}
MAT = [[0.11, -0.21, 0.982], [0.26, -0.055, 0.982], [0.26, 0.09, 0.982]]


def zone(p):
    x, y, z = p
    for name, (a, b, c, d, floor) in SURFACES.items():
        if a <= x <= c and b <= y <= d and floor + 0.009 < z < floor + 0.145:
            return name
    return None


def harvest(order):
    return order["station"] != "TS-01"


def seed(order):
    return int(order["reset_reference"].split("/")[1])


def setup(order):
    if harvest(order):
        return CELLS[order["station"]]
    dock = DOCKS[order["reset_reference"]]
    if "study_offset_xy" not in order:
        return dock
    if order["id"] in ORDERS:
        raise ValueError("a research reset needs an independent identity")
    dx, dy = order["study_offset_xy"]
    x,y,z = dock["base"]
    return dict(dock, base=[x+dx, y+dy, z])


def dock_variant(order, dx, dy):
    """Shift only the workstation dock. Never replace a frozen benchmark reset."""
    if harvest(order) or order["id"] not in ORDERS:
        raise ValueError("requires a registered sorting station")
    offset = [float(dx),float(dy)]
    return dict(order, id="dock_"+digest([order,offset])[:16],
                source_order=order["id"], study_offset_xy=offset)


def signature(order):
    scene = RESETS[str(seed(order))] if harvest(order) else [SURFACES, MAT, SPEC["sorting_sha256"]]
    parent = order.get("source_order", order["id"])
    return digest([SPEC, order, setup(order), scene, WAYPOINTS[parent]])


def initial_inventory(order):
    groups = {
        "infeed": range(1, 20),
        "rollers": [20],
        "mat": [21],
        "G1": range(22, 28),
        "G2": range(28, 32),
        "G3": range(32, 37),
    }
    locations = {f"TS_F{i:03d}": name for name, items in groups.items() for i in items}
    if order["type"] != "select":
        del locations["TS_F021"]
    if order["type"] == "grade":
        locations.update(dict.fromkeys(["TS_F024", "TS_F028", "TS_F036"], "mat"))
    if order["type"] == "repair":
        locations.update(TS_F024="G2", TS_F028="G1")
    return locations
