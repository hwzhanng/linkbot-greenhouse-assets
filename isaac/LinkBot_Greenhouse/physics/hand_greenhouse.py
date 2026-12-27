"""Load the full hand-contact crop and couple the native PhysX fruit surface to the canopy."""

import json
from pathlib import Path
from functools import lru_cache

from pxr import Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scenes/greenhouse_hand.usda"


@lru_cache(maxsize=8)
def _asset_json(path, modification_time, size):
    return json.loads(path.read_text())


def read_asset_json(path):
    """Memoize read-only authoring data while repeated episodes use the same release."""
    info = path.stat()
    return _asset_json(path, info.st_mtime_ns, info.st_size)


def configure_contact_capacity(scene_prim):
    """Reserve broad-phase pair storage for simultaneous initialization of the full crop."""
    from pxr import PhysxSchema

    scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
    scene.CreateFrictionOffsetThresholdAttr(0.001)
    scene.CreateFrictionCorrelationDistanceAttr(0.001)
    scene.CreateMaxVelocityIterationCountAttr(0)
    scene.CreateEnableExternalForcesEveryIterationAttr(True)
    scene.CreateEnableCCDAttr(True)
    scene.CreateBounceThresholdAttr(0.10)
    pairs = scene.CreateGpuFoundLostPairsCapacityAttr()
    if (pairs.Get() or 0) < 1048576:
        pairs.Set(1048576)


def add_greenhouse(stage, path="/World/Crop", *, wetness=None):
    """Place the greenhouse at its authored metre-scale world frame before reset."""
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            configure_contact_capacity(prim)
    node = UsdGeom.Xform.Define(stage, path)
    node.GetPrim().GetReferences().AddReference(str(SCENE))
    import os

    fraction = (
        float(os.getenv("LINKBOT_WETNESS", "0")) if wetness is None else float(wetness)
    )
    if not 0 <= fraction <= 1:
        raise ValueError("Surface wetness must lie between zero and one")
    previous = node.GetPrim().GetCustomDataByKey("harvestWetness") or 0.0
    if previous != fraction:
        from fruit_contact import CONFIG

        def scale(f):
            return 1 - f * CONFIG["wet_friction_reduction"]

        mats = [
            p.GetChild("Surface")
            for p in stage.GetPrimAtPath(path + "/SoftFruit").GetChildren()
        ]
        mats += [
            stage.GetPrimAtPath(path + "/HandMaterials/" + k)
            for k in ("Leaf", "Branch", "Pedicel", "Truss")
        ]
        for p in mats:
            if p and p.HasAPI(UsdPhysics.MaterialAPI):
                m = UsdPhysics.MaterialAPI(p)
                for attr in (m.GetStaticFrictionAttr(), m.GetDynamicFrictionAttr()):
                    attr.Set(float(attr.Get()) * scale(fraction) / scale(previous))
        node.GetPrim().SetCustomDataByKey("harvestWetness", fraction)
    return node


def shell_paths(asset, fruit_keys):
    return {
        key: {"paths": [f"{asset}/SoftFruit/{key}/Patch{i:02d}" for i in range(26)]}
        for key in fruit_keys
    }


def baked_visual_data(stage, asset, fruit_ids):
    """Link selected source render meshes to their already-authored physical sectors."""
    from soft_fruit import DIRECTIONS
    import numpy as np

    if not fruit_ids:
        return {}
    records = read_asset_json(HERE / "build/canopy_organs.json")
    table = read_asset_json(HERE / "build/sorting.json")
    keys = {r["id"]: key for key, r in records.items() if r["kind"] == "Fruit"}
    cache = UsdGeom.XformCache()
    active = {}
    for fid in dict.fromkeys(fruit_ids):
        if fid in keys:
            key = keys[fid]
            core = stage.GetPrimAtPath(asset + "/Context/SimFruit/" + key)
            prefix = "Berry_"
        elif fid in table["bodies"]:
            key = fid.replace("-", "_")
            core = stage.GetPrimAtPath(asset + "/Station/Fruit/" + key)
            part = next(
                i
                for i, p in enumerate(table["parts"])
                if p["body"] == fid and p["pericarp"]
            )
            prefix = f"M{part}_"
        else:
            raise ValueError(f"Unknown fruit ID {fid}")
        root = asset + "/SoftFruit/" + key
        mesh = next(
            p
            for p in Usd.PrimRange(core)
            if p.IsA(UsdGeom.Mesh) and p.GetName().startswith(prefix)
        )
        positions = np.array(
            [
                stage.GetPrimAtPath(root + f"/Spring{i:02d}")
                .GetAttribute("physics:localPos0")
                .Get()
                for i in range(26)
            ]
        )
        geo = np.array(
            core.GetChild("InnerKernel").GetAttribute("xformOp:translate").Get()
        )
        drawable = UsdGeom.Mesh(mesh)
        raw = np.array(drawable.GetPointsAttr().Get())
        transform = np.array(cache.GetLocalToWorldTransform(mesh))
        origin = np.array(cache.GetLocalToWorldTransform(core).ExtractTranslation())
        local = raw @ transform[:3, :3] + transform[3, :3] - origin
        rays = local - geo
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1.0e-12)
        score = rays @ DIRECTIONS.T
        weights = np.exp(34 * (score - score.max(axis=1, keepdims=True)))
        weights /= weights.sum(axis=1, keepdims=True)
        active[key] = dict(
            path=root,
            rigid_path=str(core.GetPath()),
            paths=[root + f"/Patch{i:02d}" for i in range(26)],
            locations=positions,
            drawable=drawable,
            raw=raw,
            local=local,
            weights=weights,
            inv_visual=np.linalg.inv(transform[:3, :3]),
        )
    return active


class CanopyInteraction:
    """Run once per physics step of an Isaac Lab SimulationContext, after its reset."""

    def __init__(self, sim, asset="/World/Crop", *, sector_tissue=True):
        self.sim = sim
        self.asset = asset
        self.sector_tissue = sector_tissue
        self._bind()
        if not hasattr(sim, "crop_interactions"):
            sim.crop_interactions = []
        sim.crop_interactions.append(self)
        from harvest_context import HarvestContext

        self.timeline_callbacks = []
        if not isinstance(sim, HarvestContext):
            from isaacsim.core.simulation_manager import SimulationManager, IsaacEvents

            self.timeline_callbacks = [
                SimulationManager.register_callback(
                    self._on_stop, IsaacEvents.TIMELINE_STOP
                ),
                SimulationManager.register_callback(
                    self._on_ready, IsaacEvents.PHYSICS_READY
                ),
            ]

    def _on_stop(self, event):
        self._prepare_reset()

    def _on_ready(self, event):
        if self.subscription is None:
            self._bind()

    def _bind(self):
        sim, asset = self.sim, self.asset
        from omni.physx import get_physx_interface
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools
        from canopy_fracture import CanopyFracture, TrussFlexure
        from crop_recontact import Recontact

        def read(name):
            return read_asset_json(HERE / name)

        context = asset + "/Context"
        views = {
            kind: sim.physics_sim_view.create_rigid_body_view(
                context + "/Sim" + kind + "/*"
            )
            for kind in ("Fruit", "Truss", "Pedicel", "Branch", "Leaf")
        }
        device = views["Fruit"].get_transforms().device
        records = read("build/canopy_organs.json")
        values = read("build/canopy_physics_values.json")
        active = shell_paths(
            asset, (path.rsplit("/", 1)[-1] for path in views["Fruit"].prim_paths)
        ) if self.sector_tissue else {}
        self.fracture = CanopyFracture(
            sim.stage, context, views["Fruit"], views["Truss"], records, values, compute_device=sim.cfg.device
        )
        self.flexure = TrussFlexure(
            sim.stage,
            context,
            views,
            records,
            values,
            read("canopy_parameters.json"),
            device,
            active,
        )
        self.recontact = Recontact(sim.stage, views, records, active)
        self.stream = get_physx_interface().get_simulation_event_stream_v2()

        def on_break(event):
            if event.type == int(SimulationEvent.JOINT_BREAK):
                joint = str(
                    PhysicsSchemaTools.decodeSdfPath(*event.payload["jointPath"])
                )
                if joint.startswith(context + "/Joints/"):
                    name = joint.rsplit("/", 1)[-1]
                    self.broken.add(name)
                    self.fracture.native_break(name)
                    self.flexure.release(name)

        self.subscription = self.stream.create_subscription_to_pop(on_break)
        from fruit_history import FruitHistory

        self.history = FruitHistory(sim, asset, views["Fruit"], records) if self.sector_tissue else None
        self.station_history = None
        station = sim.stage.GetPrimAtPath(asset + "/Station/Fruit")
        if station:
            members = {
                str(p.GetPath()): p.GetName()
                for p in station.GetChildren()
                if sim.stage.GetPrimAtPath(
                    asset + "/SoftFruit/" + p.GetName() + "/Patch00"
                )
            }
            if members:
                station_records = {
                    fid.replace("-", "_"): row
                    for fid, row in read("build/sorting.json")["bodies"].items()
                }
                cores = sim.physics_sim_view.create_rigid_body_view(
                    asset + "/Station/Fruit/TS_F*"
                )
                self.station_history = FruitHistory(
                    sim,
                    asset,
                    cores,
                    station_records,
                    fixture_keys=members,
                    fixture_patch_pattern=asset + "/SoftFruit/TS_F*/Patch*",
                )
        self.broken = set()
        self.elapsed = 0.0

    def step(self, render=False):
        dt = self.sim.get_physics_dt()
        if self.history is not None:
            self.history.step(dt)
        if self.station_history is not None:
            self.station_history.step(dt)
        self.flexure.integrate(dt)
        self.sim.step(render=render)
        self.stream.pump()
        for name, _, _ in self.fracture.update(self.flexure, dt):
            self.broken.add(name)
            self.flexure.release(name)
        self.elapsed += dt
        self.recontact.update()

    def _prepare_reset(self):
        self.subscription = None
        self.flexure.close()
        self.recontact.reset()
        for name in self.broken:
            joint = UsdPhysics.Joint.Get(
                self.sim.stage, self.asset + "/Context/Joints/" + name
            )
            if joint:
                joint.GetJointEnabledAttr().Set(True)
        self.broken.clear()

    def reset(self):
        """Start a new episode, rebuilding the native actors as well as the canopy state."""
        self.sim.reset()

    def close(self):
        from isaacsim.core.simulation_manager import SimulationManager

        for token in self.timeline_callbacks:
            SimulationManager.deregister_callback(token)
        self.timeline_callbacks.clear()
        self._prepare_reset()
        if self in self.sim.crop_interactions:
            self.sim.crop_interactions.remove(self)
