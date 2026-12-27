"""TS-01 USD workcell, simulated through the same A7 and G20 drive ports as harvest."""

import hashlib
import json
from collections import defaultdict

import numpy as np

from module.rsi.benchmark.orders import MAT, SPEC, initial_inventory, zone


class SortingCell:
    def __init__(self, root, station, control_hz, hand_mount):
        from harvest_context import HarvestContext, harvest_config
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics
        from robot import Robot, spawn

        from backends.pick_basket import apply_home

        order = station["order"]
        src = root / "physics/scenes/sorting.usdc"
        if hashlib.sha256(src.read_bytes()).hexdigest() != SPEC["sorting_sha256"]:
            raise ValueError("unrecognised TS-01")
        self.substeps = station["hz"] // control_hz
        if self.substeps * control_hz != station["hz"]:
            raise ValueError("nonintegral physics step")
        cfg = harvest_config(station["hz"])
        # TS-01 has no deformable crop kernels. Use the native CPU TGS solver with CCD.
        cfg.device = "cpu"
        cfg.physx.max_velocity_iteration_count = 4
        cfg.physx.max_position_iteration_count = 32
        self.sim = HarvestContext(cfg)
        self.sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
        stage = self.sim.stage
        table = UsdGeom.Xform.Define(stage, "/World/Table").GetPrim()
        table.GetReferences().AddReference(str(src))
        fruit = table.GetChild("Fruit")
        raw = json.loads((root / "physics/build/sorting.json").read_text())["bodies"]
        self.maturity = {k.replace("-", "_"): v["maturity"] for k, v in raw.items()}
        if len(self.maturity) != 36:
            raise ValueError("TS-01 asset incomplete")
        # Reset-only fixture changes. All subsequent motion is native rigid-body simulation.
        if order["type"] != "select":
            fruit.GetChild("TS_F021").SetActive(False)
            del self.maturity["TS_F021"]
        if order["type"] == "grade":
            for name, pos in zip(
                ("TS_F024", "TS_F028", "TS_F036"), station.get("mat", MAT), strict=True
            ):
                fruit.GetChild(name).GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
        if order["type"] == "repair":
            a, b = [
                fruit.GetChild(name).GetAttribute("xformOp:translate")
                for name in ("TS_F024", "TS_F028")
            ]
            pos = a.Get(), b.Get()
            a.Set(Gf.Vec3d(pos[1][0], pos[1][1], pos[1][2] + 0.01))
            b.Set(Gf.Vec3d(pos[0][0], pos[0][1], pos[0][2] + 0.01))
        for body in fruit.GetChildren():
            if not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError("nonphysical fruit")
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
            PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateMaxDepenetrationVelocityAttr(0.1)
        spawn(stage, position=station["base"], yaw_degrees=station["yaw"])
        self.sim.reset()
        self.robot = Robot(self.sim)
        self.robot.reset()
        apply_home(self.robot, station.get("initial_joints_rad", {}), hand_mount)
        self.fruit = self.sim.physics_sim_view.create_rigid_body_view("/World/Table/Fruit/*")
        self.keys = [path.split("/")[-1] for path in self.fruit.prim_paths]
        if set(self.keys) != set(initial_inventory(order)):
            raise ValueError("missing dynamic bodies")

    def step(self, targets):
        self.robot.command(targets)
        for _ in range(self.substeps):
            self.sim.step(render=False)
        return self.observation()

    def observation(self):
        return dict(
            joints=self.robot.view.get_dof_positions().clone(),
            fruit_poses=self.fruit.get_transforms().clone(),
        )

    def close(self):
        self.fruit = None


class Inventory:
    """Capture actual hand/fruit and table contacts at every 120 Hz control boundary."""

    def __init__(self, scene, order):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, Sdf

        def actor(path):
            return PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))

        self.scene = scene
        cell = scene.workcell
        self.names = cell.keys
        self.hands = {}
        self.links = []
        for i, name in enumerate(cell.robot.view.shared_metatype.link_names):
            if "_hand_" in name:
                self.hands[actor("/World/Robot/" + name)] = name
                self.links.append(i)
        self.fruits = {actor(path): key for path, key in zip(cell.fruit.prim_paths, self.names)}
        self.fixture = {
            actor(p.GetPath())
            for p in cell.sim.stage.GetPrimAtPath("/World/Table/Fixture").GetChildren()
        }
        self.contacts = defaultdict(set)
        self.touches = set()
        self.tick = 0
        self.events = []
        self.positions = cell.fruit.get_transforms()[:, :3].cpu().numpy().copy()
        self.start = self.positions.copy()
        self.rows = {}
        self.series = []
        for key, p in zip(self.names, self.start):
            if zone(p) != initial_inventory(order)[key]:
                raise ValueError(f"fruit outside initial area {key} {p}")
            self.rows[key] = dict(
                start=p.tolist(),
                maturity=cell.maturity[key],
                contact=0,
                lift=0,
                carry=0,
                release=0,
                support=False,
                stable=0,
                ground=False,
                grasping=False,
                sides=[],
            )
        self.subscription = get_physx_simulation_interface().subscribe_full_contact_report_events(
            self.on_contact
        )

    def on_contact(self, headers, points, anchors):
        for h in headers:
            if not h.num_contact_data and not h.num_friction_anchors_data:
                continue
            for x, y, z in ((h.actor0, h.actor1, h.collider1), (h.actor1, h.actor0, h.collider0)):
                key = self.fruits.get(x)
                if not key:
                    continue
                if y in self.hands:
                    self.contacts[key].add(self.hands[y])
                elif y in self.fixture or z in self.fixture or y in self.fruits:
                    self.touches.add(key)

    def observe(self, obs):
        self.tick += 1
        points = obs["fruit_poses"][:, :3].cpu().numpy().copy()
        motion = np.linalg.norm(points - self.positions, axis=1) * self.scene.rate
        travel = np.linalg.norm(points[:, :2] - self.start[:, :2], axis=1)
        for i, k in enumerate(self.names):
            p = points[i]
            f = self.rows[k]
            touching = bool(self.contacts.get(k))

            def mark(event):
                self.events.append(dict(tick=self.tick, event=event, fruit=k, zone=zone(p)))

            if touching:
                if not f["grasping"]:
                    mark("contact")
                f["contact"] = f["contact"] or self.tick
                f["sides"] = sorted(set(f["sides"]) | {n.split("_")[0] for n in self.contacts[k]})
                f["release"] = 0
                f["support"] = False
                if not f["lift"] and p[2] - self.start[i, 2] > 0.02:
                    f["lift"] = self.tick
                    mark("lift")
                if f["lift"] and not f["carry"] and travel[i] > 0.035:
                    f["carry"] = self.tick
                    mark("carried")
            elif f["grasping"]:
                f["release"] = self.tick
                mark("release")
            if p[2] < 0.88 and not f["ground"]:
                f["ground"] = True
                mark("ground")
            current_area = zone(p)
            if current_area != zone(self.positions[i]):
                f["stable"] = 0
                f["support"] = False
            if k in self.touches and not touching:
                f["support"] = True
            f["stable"] = (
                f["stable"] + 1 if not touching and motion[i] < 0.035 and current_area else 0
            )
            f["grasping"] = touching
            if f["carry"] and f["stable"] == round(0.25 * self.scene.rate):
                mark("settled")
        self.positions = points
        self.series.append(
            (
                np.rint(points * 10000).astype("i").tolist(),
                {k: sorted(v) for k, v in self.contacts.items()},
                sorted(self.touches),
            )
        )
        self.contacts.clear()
        self.touches.clear()

    def report(self):
        robot = self.scene.workcell.robot
        links = robot.view.get_link_transforms()[0, self.links, :3].cpu().numpy()
        valid = not any(row["grasping"] for row in self.rows.values())
        # Both G20 hands must be outside the task's receptacles and clear of all fruit.
        clear = bool(
            valid
            and np.min(np.linalg.norm(links[:, None, :] - self.positions, axis=-1)) > 0.085
            and not any(zone(p) for p in links)
        )
        return dict(
            hand_clear=clear,
            fruit={
                k: dict(self.rows[k], end=p.tolist()) for k, p in zip(self.names, self.positions)
            },
            events=self.events,
        )
