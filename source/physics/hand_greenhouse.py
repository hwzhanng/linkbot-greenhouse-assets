"""Load the full hand-contact crop and couple the native PhysX fruit surface to the canopy."""

import json
from pathlib import Path

from pxr import Usd, UsdGeom, UsdPhysics

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scenes/greenhouse_hand.usda"


def configure_contact_capacity(scene_prim):
    """Reserve broad-phase pair storage for simultaneous initialization of the full crop."""
    from pxr import PhysxSchema

    scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
    pairs = scene.CreateGpuFoundLostPairsCapacityAttr()
    if (pairs.Get() or 0) < 1048576:
        pairs.Set(1048576)


def add_greenhouse(stage, path="/World/Crop"):
    """Place the greenhouse at its authored metre-scale world frame before reset."""
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            configure_contact_capacity(prim)
    node = UsdGeom.Xform.Define(stage, path)
    node.GetPrim().GetReferences().AddReference(str(SCENE))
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
    records = json.loads((HERE / "build/canopy_organs.json").read_text())
    table = json.loads((HERE / "build/sorting.json").read_text())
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
    """Run once per physics step of a CPU Isaac Lab SimulationContext, after its reset."""

    def __init__(self, sim, asset="/World/Crop"):
        from omni.physx import get_physx_interface
        from omni.physx.bindings._physx import SimulationEvent
        from pxr import PhysicsSchemaTools
        from canopy_fracture import CanopyFracture, TrussFlexure
        from crop_recontact import Recontact

        def read(name):
            return json.loads((HERE / name).read_text())

        context = asset + "/Context"
        views = {
            kind: sim.physics_sim_view.create_rigid_body_view(
                context + "/Sim" + kind + "/*"
            )
            for kind in ("Fruit", "Truss", "Pedicel", "Branch", "Leaf")
        }
        device = views["Fruit"].get_transforms().device
        if device.type != "cpu":
            raise ValueError("The whole-canopy contact callback requires CPU PhysX.")
        records = read("build/canopy_organs.json")
        values = read("build/canopy_physics_values.json")
        active = shell_paths(
            asset, (path.rsplit("/", 1)[-1] for path in views["Fruit"].prim_paths)
        )
        self.fracture = CanopyFracture(
            sim.stage, context, views["Fruit"], views["Truss"], records, values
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
                    self.fracture.native_break(name)
                    self.flexure.release(name)

        self.subscription = self.stream.create_subscription_to_pop(on_break)
        self.sim = sim
        self.elapsed = 0.0

    def step(self, render=False):
        dt = self.sim.get_physics_dt()
        self.flexure.integrate(dt)
        self.sim.step(render=render)
        self.stream.pump()
        for name, _, _ in self.fracture.update(self.flexure, dt):
            self.flexure.release(name)
        self.elapsed += dt
        if self.elapsed >= 0.05:
            self.recontact.update()
            self.elapsed %= 0.05

    def close(self):
        self.subscription = None
        self.flexure.close()
