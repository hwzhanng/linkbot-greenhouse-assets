"""Load the delivered geometry in CPU PhysX and exercise all ten distal segments."""

import argparse
import json
import os
from pathlib import Path
import sys
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument(
    "--asset",
    choices=["robot_contact", "robot_convex_candidate"],
    default="robot_contact",
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True, device="cpu")
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np
import torch
from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema, Usd
from omni.physx import get_physx_scene_query_interface
from isaaclab.sim import SimulationContext, SimulationCfg

OUT = Path(__file__).resolve().parent / "rebuilt"
TERMINALS = ["thumb_link4", "index_link3", "middle_link3", "ring_link3", "little_link3"]


def run():
    file = OUT / (args.asset + ".usda")
    data = json.loads((OUT / "inventory.json").read_text())
    source = Usd.Stage.Open(str(file))
    shaped = [p for p in source.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len({p.GetParent().GetName() for p in shaped}) == 61
    assert all(not p.HasAPI(UsdPhysics.RigidBodyAPI) for p in source.Traverse())
    sim = SimulationContext(
        SimulationCfg(dt=1 / 480, device="cpu", enable_scene_query_support=True)
    )
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    UsdGeom.Xform.Define(
        stage, "/World/Assembly"
    ).GetPrim().GetReferences().AddReference(str(file))
    cells = []
    balls = []
    for i, r in enumerate(data["links"]):
        name = r["name"]
        if r["marker"]:
            continue
        center = 2 * np.array([3 + i % 10, i // 10, 0.5], float)
        root = f"/World/Test/{name}"
        prim = UsdGeom.Xform.Define(stage, root)
        prim.GetPrim().GetReferences().AddReference(str(file), "/Robot/" + name)
        points = np.array(
            UsdGeom.Mesh(source.GetPrimAtPath("/Robot/" + name + "/Shell"))
            .GetExtentAttr()
            .Get()
        )
        matrix = Gf.Matrix4d(1).SetTranslate(Gf.Vec3d(*(center - points.mean(0))))
        prim.MakeMatrixXform().Set(matrix)
        cells.append((name, root, center, points[1] - points[0]))
        if name.split("_hand_")[-1] in TERMINALS:
            probe_path = "/World/Probes/" + name
            sphere = UsdGeom.Sphere.Define(stage, probe_path)
            sphere.CreateRadiusAttr(0.004)
            sphere.AddTranslateOp().Set(Gf.Vec3d(*(center + [0, 0, 0.4])))
            body = sphere.GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(body)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.02)
            UsdPhysics.CollisionAPI.Apply(body)
            PhysxSchema.PhysxCollisionAPI.Apply(body).CreateContactOffsetAttr(0.0004)
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0)
            balls.append(name)
    sim.reset()
    sim.step(render=False)
    query = get_physx_scene_query_interface()
    hits = {}
    releases = {}
    for name, path, c, e in cells:
        count = 0
        for dx, dy in [
            (0, 0),
            (0.21, 0),
            (-0.21, 0),
            (0, 0.21),
            (0, -0.21),
            (0.24, 0.24),
            (-0.24, -0.24),
            (0.488, 0),
            (-0.488, 0),
            (0, 0.488),
            (0, -0.488),
        ]:
            # Start directly above just this isolated link, below its staged probe.
            start = c + np.array([dx * e[0], dy * e[1], e[2] / 2 + 0.04])
            hit = query.raycast_closest(
                tuple(start), (0, 0, -1), float(e[2] + 0.08), bothSides=True
            )
            if hit.get("hit") and str(hit["collision"]).startswith(path + "/"):
                count += 1
                if name in balls and name not in releases:
                    releases[name] = list(hit["position"])
        hits[name] = count
    assert all(hits.values()), [k for k, v in hits.items() if v == 0]
    assert len(releases) == 10
    engine = sim.physics_sim_view
    probes = engine.create_rigid_body_view("/World/Probes/*")
    assert probes.count == 10
    names = [p.split("/")[-1] for p in probes.prim_paths]
    # One contact view per probe avoids any assumption about tensor ordering.
    per_ball = [engine.create_rigid_contact_view(p) for p in probes.prim_paths]
    idx = torch.arange(10, dtype=torch.int32)
    pose = probes.get_transforms().clone()
    pose[:, :3] = torch.tensor(
        [np.asarray(releases[n]) + [0, 0, 0.034] for n in names], dtype=torch.float32
    )
    probes.set_transforms(pose, idx)
    probes.set_velocities(torch.zeros((10, 6)), idx)
    forces = []
    height = []
    for _ in range(144):
        sim.step(render=False)
        forces.append(
            [float(s.get_net_contact_forces(dt=1 / 480).norm()) for s in per_ball]
        )
        height.append(probes.get_transforms()[:, 2].numpy().copy())
    f = np.array(forces)
    z = np.array(height)
    assert np.isfinite(f).all() and np.isfinite(z).all()
    trial = {}
    for i, n in enumerate(names):
        ids = np.flatnonzero(f[:, i] > 0.03)
        assert len(ids) > 0, n
        trial[n] = dict(
            first_contact_s=float((ids[0] + 1) / 480),
            steps_with_contact=int(len(ids)),
            peak_force_N=float(f[:, i].max()),
        )
    result = dict(
        source_sha=data["commit"],
        stage=file.name,
        sim="Isaac Lab 2.3.2 / Isaac Sim 5.1.0 CPU PhysX",
        hz=480,
        steps=144,
        full_assembly_collision_shapes=len(shaped),
        isolated_links_with_hits=sum(v > 0 for v in hits.values()),
        rays_per_link=11,
        hits_by_link=hits,
        probe_radius_m=0.004,
        probe_mass_kg=0.020,
        probe_clearance_m=0.030,
        fixed_distal_links_contacted=len(trial),
        per_finger=trial,
    )
    (OUT / (args.asset + "_isaac.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Verified",
        file.name,
        len(hits),
        "links",
        len(trial),
        "distal contacts",
        flush=True,
    )


try:
    run()
except Exception:
    import traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
