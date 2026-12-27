"""Aisle-mounted arm, calibrated external survey camera and an open collection basket."""

import json
from pathlib import Path
from functools import lru_cache

import numpy as np

RIPE = {"Red", "Deep red"}
INNER = np.array([0.32, 0.34])
FLOOR, RIM, WALL = 0.48, 0.76, 0.014


@lru_cache(maxsize=2)
def _organ_records(path, modified_ns, size):
    return json.loads(path.read_text())


def organ_records(root):
    path = Path(root) / "physics/build/canopy_organs.json"
    stat = path.stat()
    return _organ_records(path, stat.st_mtime_ns, stat.st_size)


def clear_basket_footprint(root, station):
    """Find nearby aisle space clear of the authored crop, including the open basket mouth."""
    desired = np.asarray(station["basket"], dtype=float)
    base = np.asarray(station["base"][:2])
    half = INNER / 2 + WALL + 0.025
    with np.load(Path(root) / "physics/build/canopy_contact_bounds.npz") as collision:
        bounds = collision["ranges"]
    # Include the stand, walls and the first 8 cm above the rim used when releasing fruit.
    nearby = ((bounds[:, 0, 2] < RIM + 0.08) & (bounds[:, 1, 2] >= 0)
              & (bounds[:, 1, :2] >= desired - 0.6 - half).all(axis=1)
              & (bounds[:, 0, :2] <= desired + 0.6 + half).all(axis=1))
    low, high = bounds[nearby, 0, :2], bounds[nearby, 1, :2]
    offsets = sorted(((dx, dy) for dx in range(-12, 13) for dy in range(-12, 13)),
                     key=lambda xy: (xy[0]**2 + xy[1]**2, abs(xy[0]), xy))
    for offset in offsets:
        xy = desired + 0.05 * np.array(offset)
        if np.linalg.norm(xy - base) > 0.70:
            continue
        if not ((low <= xy + half) & (high >= xy - half)).all(axis=1).any():
            return xy.tolist()
    raise ValueError(f"No crop-free basket footprint within reach at {station['plant']}")


def station_for(root, plant):
    records = organ_records(root)
    centers = [
        r["center"]
        for r in records.values()
        if r["plant"] == plant
        and r["kind"] == "Fruit"
        and r["maturity"] in RIPE
        and 0.68 < r["center"][2] < 1.30
    ]
    if len(centers) < 3:
        raise ValueError(f"Insufficient catalogued ripe fruit on {plant}")
    xy = np.median(centers, axis=0)[:2]
    # Interior aisles. Sign denotes the side of the bed occupied by the pedestal.
    row = int(plant[1:3])
    sign = 1 if row in (1, 3, 5) else -1
    site = np.r_[xy, 1.05]
    base = site + [sign * 0.59, sign * 0.215, 0.195]
    eye = base + [sign * 0.025, -sign * 0.47, 0.035]
    basket = base[:2] + [-sign * 0.075, -sign * 0.56]
    return {
        "plant": plant,
        "base": base.tolist(),
        "yaw": 0 if sign == 1 else 180,
        "site": site.tolist(),
        "eye": eye.tolist(),
        "basket": basket.tolist(),
        "basket_inner_m": INNER.tolist(),
        "basket_floor_m": FLOOR,
        "basket_rim_m": RIM,
    }


def build_basket(stage, station, root="/World/HandContact/PickBasket", *, collider="box"):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    if collider not in ("box", "mesh"):
        raise ValueError(f"Unknown basket collider {collider!r}")
    UsdGeom.Xform.Define(stage, root)
    mat = UsdShade.Material.Define(stage, root + "/Polymer")
    material = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    material.CreateStaticFrictionAttr(0.55)
    material.CreateDynamicFrictionAttr(0.43)
    material.CreateRestitutionAttr(0.08)
    x, y = station["basket"]
    a, b = INNER
    h = RIM - FLOOR

    def box(name, position, size):
        # Author the eight vertices directly in metres for identical collider/render bounds.
        node = UsdGeom.Mesh.Define(stage, root + "/" + name)
        half = np.asarray(size) / 2
        signs = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
            ]
        )
        points = np.asarray(position) + signs * half
        node.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
        node.CreateFaceVertexCountsAttr([4] * 6)
        node.CreateFaceVertexIndicesAttr(
            [3, 2, 1, 0, 4, 5, 6, 7, 0, 1, 5, 4, 1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7]
        )
        node.CreateSubdivisionSchemeAttr("none")
        node.CreateDisplayColorAttr([(0.10, 0.28, 0.35)])
        UsdPhysics.CollisionAPI.Apply(node.GetPrim())
        if collider == "box":
            UsdPhysics.MeshCollisionAPI.Apply(node.GetPrim()).CreateApproximationAttr("boundingCube")
        UsdShade.MaterialBindingAPI.Apply(node.GetPrim()).Bind(
            mat, materialPurpose="physics"
        )

    box("Stand", (x, y, (FLOOR - WALL) / 2), (a * 0.68, b * 0.68, FLOOR - WALL))
    box("Bottom", (x, y, FLOOR - WALL / 2), (a + 2 * WALL, b + 2 * WALL, WALL))
    for side, suffix in [(-1, "Minus"), (1, "Plus")]:
        box(
            "X" + suffix,
            (x + side * (a + WALL) / 2, y, FLOOR + h / 2),
            (WALL, b + 2 * WALL, h),
        )
        box("Y" + suffix, (x, y + side * (b + WALL) / 2, FLOOR + h / 2), (a, WALL, h))


def apply_home(robot, initial, hand_mount):
    from robot import PARAMETERS

    if not initial and not hand_mount:
        return
    for name, angle in initial.items():
        i = robot.active.index(name)
        if not robot.lower[i] <= angle <= robot.upper[i]:
            raise ValueError(f"Station initialization exceeds limits of {name}")
        robot.home[i] = angle
    if hand_mount:
        from proto import ArmSide, HandSynergy

        g20 = hand_mount.mapper
        for side in (ArmSide.LEFT, ArmSide.RIGHT):
            raw = g20.to_g20_logical(side, HandSynergy(0, 0, 0))
            opened = hand_mount.drive(side, raw)
            slots = [robot.active.index(f"{side.value}_hand_{c.joint}") for c in g20.channels]
            robot.home[slots] = robot.home.new_tensor(opened).clamp(
                robot.lower[slots], robot.upper[slots]
            )
    q = robot.view.get_dof_positions().clone()
    q[0, robot.slots] = robot.home
    for name, params in PARAMETERS["joints"].items():
        mimic = params.get("mimic")
        if mimic and name in robot.names:
            q[0, robot.names.index(name)] = (
                q[0, robot.names.index(mimic["joint"])] * float(mimic["multiplier"])
                + float(mimic["offset"])
            )
    robot.view.set_dof_positions(q, robot.index)
    robot.command(robot.home)


def make_workcell(plant, station, control_hz, *, hand_mount=None):
    from greenhouse_robot import load_greenhouse
    from hand_greenhouse import CanopyInteraction
    from harvest_context import HarvestContext, harvest_config
    from robot import Robot, spawn
    from workcell import HarvestWorkcell

    class StationRobot(Robot):
        def reset(self):
            super().reset()
            apply_home(self, station.get("initial_joints_rad", {}), hand_mount)

    class PickWorkcell(HarvestWorkcell):
        def __init__(self):
            variant = station.get("physics_variant", "sector_reference")
            if variant not in ("sector_reference", "compliant_probe", "load_dependent_probe"):
                raise ValueError(f"Unknown station physics variant {variant!r}")
            compact = variant != "sector_reference"
            hz = station.get("probe_hz", 240) if compact else 960
            if hz < control_hz or hz % control_hz:
                raise ValueError("Station physics rate must be a multiple of the SDK rate")
            self.substeps = hz // control_hz
            cfg = harvest_config(hz)
            if compact:
                cfg.physx.max_position_iteration_count = station.get("probe_iterations", 8)
                if "probe_velocity_iterations" in station:
                    iterations = station["probe_velocity_iterations"]
                    cfg.physx.max_velocity_iteration_count = iterations
                if "probe_min_position_iterations" in station:
                    cfg.physx.min_position_iteration_count = station["probe_min_position_iterations"]
            self.sim = HarvestContext(cfg)
            self.sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
            if compact:
                load_greenhouse(self.sim.stage, plant, sector_tissue=False)
            else:
                load_greenhouse(self.sim.stage, plant)
            if compact:
                from backends.linkbot_compliant_crop import use_compliant_skins
                entries = use_compliant_skins(self.sim.stage, plant)
                from pxr import UsdPhysics
                self.fruit_materials = {}
                for body, material, profile in entries:
                    attrs = UsdPhysics.MaterialAPI(material)
                    self.fruit_materials[body.GetName()] = {
                        "k_low_N_mm": profile.k_low, "k_high_N_mm": profile.k_high,
                        "skin_static_friction": attrs.GetStaticFrictionAttr().Get(),
                        "skin_dynamic_friction": attrs.GetDynamicFrictionAttr().Get(),
                    }
            spawn(self.sim.stage, position=station["base"], yaw_degrees=station["yaw"])
            if compact and "probe_max_depenetration_m_s" in station:
                from pxr import PhysxSchema, UsdPhysics

                limit = float(station["probe_max_depenetration_m_s"])
                if not np.isfinite(limit) or limit <= 0:
                    raise ValueError("Maximum depenetration speed must be positive and finite")
                for prim in self.sim.stage.Traverse():
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(limit)
            build_basket(self.sim.stage, station, collider=station.get("basket_collider", "box"))
            if compact and "probe_velocity_iterations" in station:
                # Loading the canopy authors a zero scene cap. Restore the station
                # cap after composition, retaining each articulation's own request.
                from pxr import PhysxSchema, UsdPhysics
                physics_scene = next(p for p in self.sim.stage.Traverse() if p.IsA(UsdPhysics.Scene))
                solver = PhysxSchema.PhysxSceneAPI(physics_scene)
                solver.CreateMaxVelocityIterationCountAttr(station["probe_velocity_iterations"])
            self.sim.reset()
            self.robot = StationRobot(self.sim)
            self.robot.reset()
            if variant == "load_dependent_probe":
                from backends.linkbot_compliant_crop import LoadDependentSkin

                class LoadedCanopy(CanopyInteraction):
                    def _bind(self):
                        super()._bind()
                        self.tissue = LoadDependentSkin(entries)

                    def step(self, render=False):
                        super().step(render)
                        self.tissue.advance(self.sim.get_physics_dt())

                    def _prepare_reset(self):
                        self.tissue.close()
                        super()._prepare_reset()

                self.canopy = LoadedCanopy(self.sim, sector_tissue=False)
            else:
                self.canopy = CanopyInteraction(self.sim, sector_tissue=False) if compact else CanopyInteraction(self.sim)

    return PickWorkcell()
