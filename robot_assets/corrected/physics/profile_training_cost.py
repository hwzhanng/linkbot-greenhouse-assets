"""Measure the delivered CPU greenhouse with its actual contact callbacks, optionally with RGB-D."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

LAUNCH_ENV = os.environ.copy()
START = time.perf_counter()
from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/training_cost"
parser = argparse.ArgumentParser()
parser.add_argument(
    "--case", choices=("whole", "plant", "neighbors", "four_plants"), required=True
)
parser.add_argument("--steps", type=int, default=240)
parser.add_argument("--warmup", type=int, default=48)
parser.add_argument("--rgbd", action="store_true")
parser.add_argument(
    "--follow-fruit",
    action="store_true",
    help="Track the moving fruit center during cyclic pad contact",
)
parser.add_argument(
    "--rgbd-worker",
    action="store_true",
    help="Read RGB-D synchronously from a local Isaac Sim 6 process",
)
parser.add_argument(
    "--unloaded",
    action="store_true",
    help="Move both probe paths clear of the canopy for a matched baseline",
)
parser.add_argument("--tag", required=True)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", headless=True)
args = parser.parse_args()
if args.steps <= 0 or args.warmup < 0 or Path(args.tag).name != args.tag:
    parser.error(
        "Specify a positive step count, a nonnegative warmup and a plain output tag."
    )
if args.rgbd and args.rgbd_worker:
    parser.error("Select one camera backend.")
if args.unloaded and (args.follow_fruit or args.case == "four_plants"):
    parser.error("The unloaded control uses a fixed off-plant trajectory.")
if args.steps % 24 or args.warmup % 24 or args.device != "cpu":
    parser.error("Use whole 24-step control intervals and the production CPU callback.")
args.enable_cameras = args.rgbd
OUT.mkdir(exist_ok=True, parents=True)
app = AppLauncher(args).app

import numpy as np
import torch
import psutil
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, PhysxSchema
from isaaclab.sim import SimulationCfg, SimulationContext
from hand_greenhouse import SCENE, add_greenhouse, CanopyInteraction, baked_visual_data
from fruit_contact import bind_finger_pads

ASSET = "/World/Crop"
TARGET = "F_R02_P03_T02_02"
HZ = 480
DECIMATION = 24


def restrict_workcell(stage, records, sites):
    # Compose from the very same published shells, drives, materials and static greenhouse.
    source = Usd.Stage.Open(str(HERE / "scenes/greenhouse.usda"))
    context = source.GetPrimAtPath("/Greenhouse/Context")
    keep = [
        "/Render",
        "/OmniverseKit",
        "/World/Bench",
        "/World/HandContact",
        ASSET + "/HandMaterials",
    ]
    keep.extend(str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Scene))
    for prim in context.GetChildren():
        name = prim.GetName()
        if name == "Joints":
            names = [
                p.GetName()
                for p in prim.GetChildren()
                if any(
                    "_" + plant.replace("-", "_") + "_" in p.GetName()
                    for plant in sites
                )
            ]
        elif name in {
            "Sim" + s for s in ("Fruit", "Leaf", "Truss", "Branch", "Pedicel")
        }:
            names = [
                k
                for k, v in records.items()
                if v["plant"] in sites and name == "Sim" + v["kind"]
            ]
        else:
            keep.append(ASSET + "/Context/" + name)
            continue
        keep.extend(ASSET + "/Context/" + name + "/" + n for n in names)
    keep.extend(
        ASSET + "/SoftFruit/" + k
        for k, v in records.items()
        if v["plant"] in sites and v["kind"] == "Fruit"
    )
    stage.SetPopulationMask(Usd.StagePopulationMask([Sdf.Path(p) for p in keep]))


def resource_snapshot(worker=None):
    # Device totals include the desktop and concurrent jobs. Record process memory separately.
    device = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()[0]
    programs = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    own = [
        int(r.split(",")[1])
        for r in programs
        if r.split(",")[0].strip() == str(os.getpid())
    ]
    mb, util = map(int, device.split(","))
    child_pid = str(worker.process.pid) if worker else None
    child_mem = [
        int(r.split(",")[1]) for r in programs if r.split(",")[0].strip() == child_pid
    ]
    return dict(
        renderer_gpu_pid_mib=child_mem[0] if child_mem else None,
        renderer_rss_mib=psutil.Process(int(child_pid)).memory_info().rss / 2**20
        if child_pid
        else None,
        rss_mib=psutil.Process().memory_info().rss / 2**20,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        gpu_board_mib=mb,
        gpu_board_busy_pct=util,
        gpu_pid_mib=own[0] if own else None,
    )


def main():
    cfg = SimulationCfg(dt=1 / HZ, device="cpu", render_interval=DECIMATION)
    sim = SimulationContext(cfg)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    records = json.loads((HERE / "build/canopy_organs.json").read_text())
    with np.load(HERE / "results/hand_contact/red_tip_motion.npz") as data:
        fid = str(data["fruit"])
        assert records[TARGET]["id"] == fid
        origin = np.asarray(records[TARGET]["center"])
        opened = data["pads"][0].copy()
        closed = data["pads"][144].copy()
    targets = [TARGET]
    if args.case == "four_plants":
        targets += ["F_R03_P10_T01_02", "F_R05_P13_T02_01", "F_R06_P01_T01_04"]

    def poses_for_sites(local):
        poses = []
        for target in targets:
            r = records[target]
            assert r["template"] == records[TARGET]["template"]
            transform = np.asarray(r["matrix"]) @ np.linalg.inv(
                records[TARGET]["matrix"]
            )
            poses.extend(local @ transform.T + np.asarray(r["center"]))
        return np.array(poses)

    open_pad, closed_pad = poses_for_sites(opened), poses_for_sites(closed)
    if args.unloaded:
        open_pad[:, 2] += 4.0
        closed_pad[:, 2] += 4.0
    sites = {"R02-P03"} if args.case == "plant" else {"R02-P02", "R02-P03", "R02-P04"}
    if args.case == "four_plants":
        sites = {records[k]["plant"] for k in targets}
    if args.case != "whole":
        restrict_workcell(stage, records, sites)
    add_greenhouse(stage)
    for i, pos in enumerate(open_pad):
        sphere = UsdGeom.Sphere.Define(stage, f"/World/Bench/Pad{i}")
        sphere.CreateRadiusAttr(0.008)
        sphere.AddTranslateOp().Set(Gf.Vec3d(*pos))
        p = sphere.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr(True)
        UsdPhysics.CollisionAPI.Apply(p)
        PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
        bind_finger_pads(stage, [p.GetPath()])
    camera = None
    worker = None
    if args.rgbd or args.rgbd_worker:
        visual = baked_visual_data(stage, ASSET, [fid])
    if args.rgbd:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg

        camera = Camera(
            CameraCfg(
                prim_path="/World/Bench/Camera",
                update_period=0.0,
                height=512,
                width=640,
                data_types=["rgb", "distance_to_image_plane"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=30.0,
                    horizontal_aperture=36.0,
                    clipping_range=(0.018, 30.0),
                ),
            )
        )
        UsdLux.DomeLight.Define(stage, "/World/Bench/Light").CreateIntensityAttr(1800.0)
    print("Composed scene", args.case, flush=True)
    sim.reset()
    engine = sim.physics_sim_view
    crop = CanopyInteraction(sim)
    fruit = crop.fracture.fruit
    shell = engine.create_rigid_body_view(ASSET + "/SoftFruit/*/Patch*")
    pads = engine.create_rigid_body_view("/World/Bench/Pad*")
    contacts = []
    for site_index, target in enumerate(targets):
        filters = [f"{ASSET}/SoftFruit/{target}/Patch{j:02d}" for j in range(26)]
        pair = [
            engine.create_rigid_contact_view(
                f"/World/Bench/Pad{2 * site_index + side}", filters
            )
            for side in range(2)
        ]
        contacts.append(pair)
    if args.case == "whole":
        nfruit, npatch = 2992, 78728
    else:
        nfruit = sum(
            v["kind"] == "Fruit" and v["plant"] in sites for v in records.values()
        )
        npatch = nfruit * 26
    assert (
        fruit.count == nfruit and shell.count == npatch and pads.count == len(open_pad)
    )
    order = [int(p[-1]) for p in pads.prim_paths]
    states = pads.get_transforms().clone()
    indices = torch.arange(len(open_pad), dtype=torch.int32)
    if args.rgbd or args.rgbd_worker:
        from soft_fruit import FruitSurface

        skin = FruitSurface(engine, visual)
    if args.rgbd_worker:
        from profile_rgbd_worker import RgbdWorker

        views = [
            engine.create_rigid_body_view(f"{ASSET}/Context/Sim{kind}/*")
            for kind in ("Fruit", "Truss", "Pedicel", "Branch", "Leaf")
        ] + [pads]
        paths = [path for view in views for path in view.prim_paths]
        drawable = next(iter(visual.values()))["drawable"]
        worker = RgbdWorker(
            paths,
            str(drawable.GetPath()),
            origin,
            OUT / (args.tag + "_renderer.log"),
            LAUNCH_ENV,
        )
    if camera is not None:
        camera.set_world_poses_from_view(
            torch.tensor([origin + [-0.58, 0.09, 0.08]], dtype=torch.float32),
            torch.tensor([origin], dtype=torch.float32),
        )
        for _ in range(8):
            sim.render()
    ready = time.perf_counter() - START
    print("Ready", fruit.count, shell.count, round(ready, 2), "s", flush=True)
    snapshots = [resource_snapshot(worker)]
    latencies = []
    observation_ms = []
    peaks = []
    camera_samples = []
    blocks = []
    frame_digests = set()
    dt = 1 / HZ
    if args.follow_fruit or len(targets) > 1:
        core_indices = [
            fruit.prim_paths.index(f"{ASSET}/Context/SimFruit/{k}") for k in targets
        ]
        source_centers = np.array([records[k]["center"] for k in targets])
    for n in range(args.warmup + args.steps):
        if n == args.warmup:
            timed_start = time.perf_counter()
        begin = time.perf_counter()
        # The same periodic motion touches the same on-vine red fruit in each configuration.
        fraction = 0.5 - 0.5 * np.cos(2 * np.pi * n / 120)
        goals = open_pad + (closed_pad - open_pad) * fraction
        if args.follow_fruit or len(targets) > 1:
            # Track each free fruit's current centre during this multi-station stress case.
            centers = fruit.get_transforms()[core_indices, :3].cpu().numpy()
            goals += np.repeat(centers - source_centers, 2, axis=0)
            inward = np.repeat(centers, 2, axis=0) - goals
            goals += (
                0.004
                * fraction
                * inward
                / np.linalg.norm(inward, axis=1, keepdims=True)
            )
        states[:, :3] = torch.from_numpy(goals[order].astype("f"))
        pads.set_kinematic_targets(states, indices)
        crop.step()
        forces = [
            max(
                float(
                    sensor.get_contact_force_matrix(dt=dt).reshape(-1, 3).sum(0).norm()
                )
                for sensor in pair
            )
            for pair in contacts
        ]
        if n >= args.warmup:
            peaks.append(forces)
        if (camera is not None or worker is not None) and (n + 1) % DECIMATION == 0:
            t = time.perf_counter()
            skin.update()
            if worker is not None:
                poses = np.concatenate(
                    [view.get_transforms().cpu().numpy() for view in views]
                )
                rgb, depth = worker.observe(
                    poses, np.asarray(drawable.GetPointsAttr().Get())
                )
            else:
                sim.render()
                camera.update(1 / 20, force_recompute=True)
                buffers = camera.data.output
                rgb = buffers["rgb"][0].cpu().numpy()
                depth = buffers["distance_to_image_plane"][0].cpu().numpy()
            # Consume actual observations in host memory, as a CPU observation pipeline would.
            if n >= args.warmup:
                frame_digests.add(hashlib.blake2s(rgb[::4, ::4].tobytes()).digest())
                camera_samples.append(
                    [float(rgb.std()), float(np.mean(np.isfinite(depth)))]
                )
                observation_ms.append((time.perf_counter() - t) * 1000)
        if n >= args.warmup:
            latencies.append((time.perf_counter() - begin) * 1000)
            if len(latencies) % 24 == 0:
                blocks.append(float(np.sum(latencies[-24:])))
    wall = time.perf_counter() - timed_start
    snapshots.append(resource_snapshot(worker))
    if camera_samples:
        assert (
            np.min(camera_samples, axis=0)[0] > 5
            and np.min(camera_samples, axis=0)[1] > 0.005
        )
    if camera_samples and len(camera_samples) >= 5:
        assert len(frame_digests) > 1, "No change across captured RGB observations"
    peaks = np.asarray(peaks)
    print("Per-site peak (N)", peaks.max(axis=0).tolist(), flush=True)
    assert (
        np.all(peaks == 0) if args.unloaded else np.all(peaks.max(axis=0) > 0.05)
    ) and np.isfinite(fruit.get_transforms().cpu().numpy()).all()
    stats = lambda x: {
        key: float(fn(x))
        for key, fn in (
            ("mean", np.mean),
            ("p50", np.median),
            ("p95", lambda a: np.percentile(a, 95)),
        )
    }
    report = dict(
        case=args.case,
        tag=args.tag,
        asset_version=Path(
            Sdf.Layer.FindOrOpen(str(SCENE)).subLayerPaths[0]
        ).parent.name,
        sites=sorted(sites) if args.case != "whole" else 132,
        fruit_on_vine=fruit.count,
        patch_actors=shell.count,
        trusses=len(crop.flexure.base),
        pad_contact_steps=int((peaks.max(axis=1) > 0.05).sum()),
        max_pad_contact_N=float(peaks.max()),
        site_contact_steps=(peaks > 0.05).sum(axis=0).tolist(),
        active_sites=len(targets),
        aggregate_site_transitions_per_s=len(targets) * args.steps / DECIMATION / wall,
        follow_fruit=bool(args.follow_fruit or len(targets) > 1),
        physics_hz=HZ,
        control_hz=20,
        warmup=args.warmup,
        steps=args.steps,
        timed_wall_s=wall,
        physics_steps_per_s=args.steps / wall,
        control_transitions_per_s=args.steps / DECIMATION / wall,
        real_time_factor=args.steps / HZ / wall,
        process_start_to_ready_s=ready,
        resources=snapshots,
        step_ms=stats(latencies),
        control_interval_ms=stats(blocks),
        step_ms_raw=latencies,
        rgbd_pixels=[640, 512] if camera_samples else None,
        rgbd_backend="isaacsim6_worker"
        if worker
        else ("sim5_native" if camera else None),
        observations=len(camera_samples),
        distinct_rgb_samples=len(frame_digests),
        observation_ms=stats(observation_ms) if observation_ms else None,
        observation_quality=camera_samples,
        unloaded=args.unloaded,
        detached_count=int((~crop.fracture.active).sum()),
        detached_fruit_ids=[
            records[key]["id"]
            for key, on_vine in zip(crop.fracture.keys, crop.fracture.active.tolist())
            if not on_vine
        ],
        fracture_details=crop.fracture.failure,
    )
    (OUT / (args.tag + ".json")).write_text(json.dumps(report, indent=2))
    print(
        {
            k: report[k]
            for k in (
                "case",
                "steps",
                "physics_steps_per_s",
                "real_time_factor",
                "max_pad_contact_N",
                "resources",
            )
        },
        flush=True,
    )
    crop.close()
    if worker:
        worker.close()


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
