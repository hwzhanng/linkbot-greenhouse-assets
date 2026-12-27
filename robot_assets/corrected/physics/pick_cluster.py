"""Camera-guided Cartesian two-finger harvest. Control inputs are RGB-D detections and wrist encoders."""

import argparse
import json
import os
from pathlib import Path
from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/harvest"
parser = argparse.ArgumentParser()
parser.add_argument("--plant", action="append")
parser.add_argument("--row", type=int)
parser.add_argument("--tag", required=True)
parser.add_argument("--pad-material",choices=["DragonSkin30","SmoothRubber"],default="DragonSkin30")
parser.add_argument("--offset", type=float, default=0.0)
parser.add_argument("--controller", choices=("compliant", "straight"), default="compliant")
parser.add_argument("--mu-scale", type=float, default=1.0)
parser.add_argument(
    "--standoff",
    type=float,
    default=None,
    help="Initial distance on the approach ray in metres, at least 0.165.",
)
parser.add_argument("--grip", type=float, default=17.0)
parser.add_argument("--hz", type=int, default=240)
parser.add_argument(
    "--full-material",
    action="store_true",
    help="Use nonlinear fruit surfaces across every serviced plant, including distant clusters.",
)
parser.add_argument("--record", action="store_true")
parser.add_argument("--rank", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args = parser.parse_args()
if args.standoff is not None and args.standoff < 0.165:
    parser.error("--standoff must be at least 0.165 m")
app = AppLauncher(args).app
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdPhysics as P, PhysxSchema, PhysicsSchemaTools
from isaaclab.sim import SimulationContext, SimulationCfg
from omni.physx import get_physx_interface, get_physx_simulation_interface
from omni.physx.bindings._physx import SimulationEvent
from soft_fruit import activate_fruits, FruitSurface
from canopy_fracture import CanopyFracture, TrussFlexure
from crop_recontact import Recontact


def smooth(t, a, b):
    u = np.clip((t - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def vec(x):
    return Gf.Vec3f(*map(float, x))


def create_tool(stage, root, loc, yaw, aperture, roll=0.0):
    q = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", roll)
    qq = q.as_quat()
    from fruit_contact import counterpart, finger_material
    frame_mat=counterpart(stage,root+"/FrameMaterial",.249,.249*.8)
    padmat=finger_material(stage,root+"/PadMaterial",args.pad_material,args.mu_scale)

    def body(path, p, kinematic):
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, p)))
        xf.AddOrientOp().Set(Gf.Quatf(float(qq[3]), vec(qq[:3])))
        rb = P.RigidBodyAPI.Apply(xf.GetPrim())
        rb.CreateKinematicEnabledAttr(kinematic)
        phys = PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim())
        phys.CreateDisableGravityAttr(True)
        phys.CreateSolverPositionIterationCountAttr(64)
        phys.CreateSleepThresholdAttr(0.0)
        P.MassAPI.Apply(xf.GetPrim()).CreateMassAttr(0.09)
        return xf

    def box(path, local, size, color, material=frame_mat):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*local))
        cube.AddScaleOp().Set(vec(size))
        cube.CreateDisplayColorAttr([vec(color)])
        prim = cube.GetPrim()
        P.CollisionAPI.Apply(prim)
        col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        col.CreateContactOffsetAttr(0.0003)
        col.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

    compliant = args.controller == "compliant"
    wrist = body(root + "/Wrist", loc, not compliant)
    if compliant:
        P.MassAPI(wrist.GetPrim()).CreateMassAttr(0.45)
        body(root + "/Carriage", loc, True)
        box(root + "/Carriage/Guide", (0.133, 0, 0), (0.025, 0.033, 0.030), (0.25, 0.29, 0.31))
        mount = P.Joint.Define(stage, root + "/Mount")
        mount.CreateBody0Rel().SetTargets([root + "/Carriage"])
        mount.CreateBody1Rel().SetTargets([root + "/Wrist"])
        mount.CreateCollisionEnabledAttr(False)
        for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
            linear = axis.startswith("trans")
            drive = P.DriveAPI.Apply(mount.GetPrim(), axis)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(1800.0 if linear else 0.085)
            drive.CreateDampingAttr(39.0 if linear else 0.003)
            drive.CreateMaxForceAttr(25.0 if linear else 1.15)
    box(root + "/Wrist/Palm", (0.095, 0, 0), (0.025, 0.173, 0.027), (0.11, 0.15, 0.18))
    for j, sign in enumerate((-1, 1)):
        name = root + "/Pad" + str(j)
        pad = body(name, loc + q.apply([0, sign * aperture, 0]), False)
        PhysxSchema.PhysxContactReportAPI.Apply(pad.GetPrim()).CreateThresholdAttr(0.0)
        box(name + "/Face", (0.0, 0.0, 0.0), (0.044, 0.012, 0.036), (0.035, 0.20, 0.31), padmat)
        box(name + "/Arm", (0.053, sign * 0.003, 0.0), (0.064, 0.010, 0.020), (0.31, 0.38, 0.41))
        if compliant:
            for nz in (-1, 1):
                nm = name + ("/Lower" if nz < 0 else "/Upper")
                box(nm, (0.0, -sign * 0.004, nz * 0.022), (0.043, 0.011, 0.017), (0.035, 0.20, 0.31), padmat)
                cube = UsdGeom.Cube.Get(stage, nm)
                rot = cube.AddRotateXOp()
                rot.Set(float(-nz * sign * 28))
                ops = cube.GetOrderedXformOps()
                cube.SetXformOpOrder([ops[0], ops[2], ops[1]])
        joint = P.PrismaticJoint.Define(stage, root + "/Slide" + str(j))
        joint.CreateAxisAttr("Y")
        joint.CreateBody0Rel().SetTargets([root + "/Wrist"])
        joint.CreateBody1Rel().SetTargets([name])
        joint.CreateLocalPos0Attr(vec([0, sign * aperture, 0]))
        joint.CreateLowerLimitAttr((-0.10 if sign < 0 else 0.008) - sign * aperture)
        joint.CreateUpperLimitAttr((-0.008 if sign < 0 else 0.10) - sign * aperture)
        joint.CreateCollisionEnabledAttr(False)


def run():
    if args.device != "cpu":
        raise ValueError("Contact-pair event recording uses CPU PhysX")
    plants = args.plant or (
        [f"R{args.row:02d}-P{i:02d}" for i in range(1, 23)] if args.row else ["R03-P04"]
    )
    rec = json.loads((HERE / "build/canopy_organs.json").read_text())
    vals = json.loads((HERE / "build/canopy_physics_values.json").read_text())
    cfg = json.loads((HERE / "canopy_parameters.json").read_text())
    output = OUT / args.tag
    output.mkdir(parents=True, exist_ok=True)
    jobs = {}
    miss = {}
    for plant in plants:
        props = json.loads((OUT / "camera" / (plant + ".json")).read_text())
        red = [q for q in props if q["hue"] <= 4 and q["saturation"] >= 220 and q["visible_red"] > 0.32]
        # Prefer clearly observed, partially occluded fruit. Tie-break using image quality only.
        red.sort(key=lambda q: (not (0.12 <= q["foreground_occlusion"] <= 0.40), -q["score"]))
        if args.controller == "compliant":
            from crop_vision import accessibility

            for v in {q["view"] for q in red}:
                with np.load(OUT / "camera" / f"{plant}_v{v}.npz") as cloud:
                    for q in red:
                        if q["view"] == v:
                            q["clutter"], q["roll"] = accessibility(
                                q, cloud["depth"], cloud["camera_to_world"], float(cloud["focal_px"])
                            )
            red.sort(key=lambda q: (q["clutter"] / 100 - q["score"], q["view"]))
        distinct = []
        for q in red:
            if all(np.linalg.norm(np.subtract(q["center"], v["center"])) > 0.038 for v in distinct):
                distinct.append(q)
        if args.rank >= len(distinct):
            miss[plant] = "no red RGB-D proposal"
            continue
        q = distinct[args.rank]
        center = np.array(q["center"])
        eye = np.array(q["eye"])
        side = eye - center
        side[2] = 0
        side /= np.linalg.norm(side)
        lateral = np.cross([0, 0, 1], side)
        # Nearest authored fruit is used only for scoring and contact identity. Never correct the measured goal.
        fkeys = [k for k, r in rec.items() if r["kind"] == "Fruit" and r["plant"] == plant]
        target = min(fkeys, key=lambda k: np.linalg.norm(rec[k]["center"] - center))
        standoff = args.standoff
        if standoff is None:
            from crop_vision import approach_standoff

            distances = []
            for v in {v["view"] for v in props}:
                with np.load(OUT / "camera" / f"{plant}_v{v}.npz") as cloud:
                    distances.append(
                        approach_standoff(
                            q, cloud["depth"], cloud["camera_to_world"], float(cloud["focal_px"])
                        )
                    )
            standoff = max(distances)
        jobs[plant] = dict(
            standoff=standoff,
            det=q,
            center=center,
            side=side,
            lateral=lateral,
            yaw=np.arctan2(side[1], side[0]),
            key=target,
            start=center + side * standoff + lateral * args.offset,
            open=q["radius"] + 0.025,
        )
    if not jobs:
        (output / "report.json").write_text(json.dumps(dict(attempts=[], miss=miss)))
        return
    c = SimulationCfg(dt=1 / args.hz, device="cpu")
    c.physx.enable_external_forces_every_iteration = True
    sim = SimulationContext(c)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    stage = sim.stage
    base = "/World/Asset"
    ctx = base + "/Context"
    UsdGeom.Xform.Define(stage, base).GetPrim().GetReferences().AddReference(
        str(HERE / "scenes/greenhouse.usda")
    )
    # The entire greenhouse remains visible. Solve the serviced row and adjacent plants that can touch the cell.
    keep = set(plants)
    for plant in plants:
        idx = int(plant[5:])
        keep.update(plant[:5] + f"{j:02d}" for j in (idx - 1, idx + 1) if 1 <= j <= 22)
    records = {k: r for k, r in rec.items() if r["plant"] in keep}
    for kind in ("Fruit", "Truss", "Pedicel", "Branch", "Leaf"):
        for prim in stage.GetPrimAtPath(ctx + "/Sim" + kind).GetChildren():
            if prim.GetName() not in records:
                prim.SetActive(False)
    for prim in stage.GetPrimAtPath(ctx + "/Joints").GetChildren():
        if not any("_" + p.replace("-", "_") + "_" in prim.GetName() for p in keep):
            prim.SetActive(False)
    softkeys = {
        k
        for k, r in records.items()
        if args.full_material and r["kind"] == "Fruit" and r["plant"] in plants
    }
    for job in jobs.values():
        for k, r in records.items():
            if r["kind"] == "Fruit" and np.linalg.norm(r["center"] - job["center"]) < 0.13:
                softkeys.add(k)
    soft = activate_fruits(stage, base, [records[k]["id"] for k in sorted(softkeys)])
    for plant, j in jobs.items():
        create_tool(
            stage,
            "/World/Tools/" + plant.replace("-", "_"),
            j["start"],
            j["yaw"],
            j["open"],
            j["det"].get("roll", 0.0),
        )
    sim.reset()
    sv = sim.physics_sim_view
    views = {
        kind: sv.create_rigid_body_view(ctx + "/Sim" + kind + "/*")
        for kind in ("Fruit", "Truss", "Pedicel", "Branch", "Leaf")
    }
    fracture = CanopyFracture(stage, ctx, views["Fruit"], views["Truss"], records, vals)
    flex = TrussFlexure(stage, ctx, views, records, vals, cfg, "cpu", soft)
    rearm = Recontact(stage, views, records, soft)
    surface = FruitSurface(sv, soft) if args.record else None

    def actor(p):
        return PhysicsSchemaTools.sdfPathToInt(Sdf.Path(p))

    wrist = sv.create_rigid_body_view("/World/Tools/*/Wrist")
    pads = sv.create_rigid_body_view("/World/Tools/*/Pad*")
    ordered = [p.split("/")[-2].replace("_", "-") for p in wrist.prim_paths]
    carriage = (
        sv.create_rigid_body_view("/World/Tools/*/Carriage") if args.controller == "compliant" else wrist
    )
    cindex = np.array([ordered.index(p.split("/")[-2].replace("_", "-")) for p in carriage.prim_paths])
    base_roll = np.array([jobs[p]["det"].get("roll", 0.0) for p in ordered])
    wrist_rows = torch.arange(len(ordered), dtype=torch.int32)
    wrist_com = wrist.get_coms().numpy()[:, :3].copy()
    correction = np.zeros(len(ordered))
    padplant = [p.split("/")[-2].replace("_", "-") for p in pads.prim_paths]
    wp = np.array([ordered.index(p) for p in padplant])
    signs = np.array([-1 if p.endswith("0") else 1 for p in pads.prim_paths])
    pad_ids = {actor(p): (plant, int(p[-1])) for p, plant in zip(pads.prim_paths, padplant)}
    owners = {actor(path): key for key, data in soft.items() for path in data["paths"]}
    for view in views.values():
        owners.update({actor(p): p.rsplit("/", 1)[-1] for p in view.prim_paths})
    floor_targets = {j["key"] for j in jobs.values()}
    ground_hits = []
    events = []
    t = 0.0
    forces = {}
    contact_rows = []
    recontacts = set()
    armed = set()

    def on_contact(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            a, b = h.actor0, h.actor1
            ka = owners.get(a)
            kb = owners.get(b)
            if ka and kb and tuple(sorted((ka, kb))) in armed:
                recontacts.add(tuple(sorted((ka, kb))))
            if args.record and ((ka is None) != (kb is None)):
                key = ka or kb
                if key.startswith("F_") and key in floor_targets:
                    other = h.actor1 if ka else h.actor0
                    other_path = str(PhysicsSchemaTools.intToSdfPath(other))
                    shape = h.collider1 if ka else h.collider0
                    path = str(PhysicsSchemaTools.intToSdfPath(shape))
                    if any(
                        v in path for v in ("Floor_", "Packing_slab", "aisle", "Coir_slab", "Drain_trough")
                    ):
                        if not any(hit["key"] == key and hit["shape"] == path for hit in ground_hits):
                            ground_hits.append(dict(t=t, key=key, shape=path, body=other_path))
            for pad, obj in ((a, b), (b, a)):
                if pad not in pad_ids or obj not in owners:
                    continue
                plant, idx = pad_ids[pad]
                key = owners[obj]
                impulse = sum(
                    np.linalg.norm(np.asarray(data[i].impulse))
                    for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)
                )
                if impulse > 1e-8:
                    forces[(plant, idx, key)] = (
                        forces.get((plant, idx, key), 0.0) + float(impulse) * args.hz
                    )

    _contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
    stream = get_physx_interface().get_simulation_event_stream_v2()

    def native(e):
        if e.type == int(SimulationEvent.JOINT_BREAK):
            name = str(PhysicsSchemaTools.decodeSdfPath(*e.payload["jointPath"])).split("/")[-1]
            fracture.native_break(name)
            flex.release(name)
            events.append(dict(t=t, name=name, mechanism="native_overload"))

    _break_subscription = stream.create_subscription_to_pop(native)
    fid = {p.rsplit("/", 1)[-1]: i for i, p in enumerate(views["Fruit"].prim_paths)}
    coords = np.array([jobs[p]["center"] for p in ordered])
    axis = np.array([jobs[p]["side"] for p in ordered])
    lat = np.array([jobs[p]["lateral"] for p in ordered])
    yaw = np.array([jobs[p]["yaw"] for p in ordered])
    ap = np.array([jobs[p]["open"] for p in ordered])
    tracked = {p: [] for p in ordered}
    frames = []
    skins = []
    toolposes = []
    frame_times = []
    paths = [p for v in views.values() for p in v.prim_paths] if args.record else []
    step = 0

    def advance():
        nonlocal step
        flex.integrate(1 / args.hz)
        sim.step(render=False)
        stream.pump()
        for name, moment, angle in fracture.update(flex, 1 / args.hz):
            flex.release(name)
            events.append(dict(t=t, name=name, moment_Nm=moment, **fracture.failure[name]))
        if step % max(1, args.hz // 20) == 0:
            old = len(rearm.verified)
            rearm.update()
            armed.update(tuple(sorted(pair)) for pair in rearm.verified[old:])
        step += 1

    initial = np.array([jobs[p]["start"] for p in ordered])
    q0 = (Rotation.from_euler("z", yaw) * Rotation.from_euler("x", base_roll)).as_quat()
    carriage.set_kinematic_targets(
        torch.tensor(np.c_[initial, q0][cindex], dtype=torch.float32),
        torch.arange(len(ordered), dtype=torch.int32),
    )
    for w in range(round(0.45 * args.hz)):
        t = -0.45 + w / args.hz - 2.0
        advance()
    before = views["Fruit"].get_transforms().numpy().copy()
    distance = np.array([jobs[p]["standoff"] for p in ordered])
    lead = 1.65 if args.standoff is None else max(0.0, (args.standoff - 0.165) / 0.18)
    for n in range(round((4.4 + lead) * args.hz)):
        t = n / args.hz - lead
        # Measured camera coordinates, wrist trajectory and encoder aperture only.
        approach = 0.165 * (1 - smooth(t, 0.02, 1.02))
        if lead > 0:
            approach = approach + (distance - 0.165) * (1 - smooth(t, -lead, 0))
        withdraw = 0.145 * smooth(t, 2.80, 3.88)
        pull = 0.035 * smooth(t, 2.02, 2.9)
        if args.controller == "compliant" and 1.06 < t < 1.8:
            imbalance = np.zeros(len(ordered))
            for (p, idx, _), force in forces.items():
                imbalance[ordered.index(p)] += (2 * idx - 1) * force
            correction = np.clip(correction + np.clip(imbalance, -12, 12) * 0.0015 / args.hz, -0.012, 0.012)
        pos = (
            coords
            + axis * np.broadcast_to(approach + withdraw, (len(ordered),))[:, None]
            + lat * (args.offset + correction)[:, None]
        )
        pos[:, 2] += -pull + 0.018 * smooth(t, 3.0, 3.9)
        rot = Rotation.from_euler("z", yaw) * Rotation.from_euler(
            "x", np.full(len(ordered), 2.4 * smooth(t, 1.75, 2.9))
        )
        # Wrist roll about the approach axis introduces bending as well as twist on a sloping stalk.
        if args.controller == "compliant":
            rot = Rotation.from_euler("z", yaw + 0.80 * smooth(t, 1.82, 2.85)) * Rotation.from_euler(
                "x", base_roll + 0.58 * smooth(t, 1.88, 2.85)
            )
        quat = rot.as_quat()
        carriage.set_kinematic_targets(
            torch.tensor(np.c_[pos, quat][cindex], dtype=torch.float32),
            torch.arange(len(ordered), dtype=torch.int32),
        )
        if args.controller == "compliant":
            actual = wrist.get_transforms().numpy()
            pos = actual[:, :3]
            rot = Rotation.from_quat(actual[:, 3:])
        direction = rot.apply(np.tile([0.0, 1.0, 0.0], (len(ordered), 1)))[wp]
        cur = pads.get_transforms().numpy()
        vel = pads.get_velocities().numpy()
        separation = ((cur[:, :3] - pos[wp]) * direction).sum(1)
        gap = ap * (1 - smooth(t, 1.01, 1.48)) + 0.006 * smooth(t, 1.01, 1.48)
        command = np.clip(
            1700 * (signs * gap[wp] - separation) - 5 * (vel[:, :3] * direction).sum(1),
            -args.grip,
            args.grip,
        )
        pad_force = direction * command[:, None]
        pads.apply_forces(
            torch.tensor(pad_force, dtype=torch.float32), torch.arange(len(wp), dtype=torch.int32), True
        )
        if args.controller == "compliant":
            # The slide generates an internal force pair. Its axis passes through the wrist frame origin.
            reaction = np.zeros_like(pos)
            np.add.at(reaction, wp, -pad_force)
            moment = np.cross(-rot.apply(wrist_com), reaction)
            wrist.apply_forces_and_torques_at_position(
                torch.tensor(reaction, dtype=torch.float32),
                torch.tensor(moment, dtype=torch.float32),
                None,
                wrist_rows,
                True,
            )
        forces.clear()
        advance()
        fruits = views["Fruit"].get_transforms().numpy()
        for plant, j in jobs.items():
            key = j["key"]
            i = fid[key]
            left = forces.get((plant, 0, key), 0.0)
            right = forces.get((plant, 1, key), 0.0)
            neighbors = sorted(
                {k for (p, _, k), v in forces.items() if p == plant and k != key and v > 0.03}
            )
            if neighbors:
                contact_rows.append([n, plant, *neighbors])
            tracked[plant].append(
                [t, *fruits[i, :3], left, right, float(fracture.twist[i]), float(fracture.last_tension[i])]
            )
        if args.record and n % max(1, args.hz // 30) == 0:
            frames.append(np.vstack([v.get_transforms().numpy() for v in views.values()]).copy())
            skins.append(np.stack([d for _, d in surface.offsets()]))
            toolposes.append(
                np.vstack(
                    [
                        v.get_transforms().numpy()
                        for v in (
                            [wrist, pads, carriage] if args.controller == "compliant" else [wrist, pads]
                        )
                    ]
                ).copy()
            )
            frame_times.append(t)
    report = []
    for p, j in jobs.items():
        a = np.array(tracked[p])
        key = j["key"]
        ev = next((e for e in events if e["name"] == "AZ_" + key[2:]), None)
        tail = a[a[:, 0] >= 3.95]
        frac = float(np.mean((tail[:, 4] > 0.1) & (tail[:, 5] > 0.1)))
        displacement = tail[:, 1:4].mean(0) - before[fid[key], :3]
        outward = float(displacement @ j["side"])
        dist = float(np.linalg.norm(displacement))
        err = float(np.linalg.norm(np.array(records[key]["center"]) - j["center"]))
        neighbors = {k for row in contact_rows if row[1] == p for k in row[2:]}
        report.append(
            dict(
                plant=p,
                standoff_m=j["standoff"],
                target=records[key]["id"],
                maturity=records[key]["maturity"],
                detection=j["det"],
                localization_error_m=err,
                peak_pad_forces_N=a[:, 4:6].max(0).tolist(),
                final_bilateral_contact_fraction=frac,
                detach=ev,
                withdrawal_m=dist,
                outward_travel_m=outward,
                neighbor_fruit=sorted(k for k in neighbors if k.startswith("F_")),
                other_organs=sorted(neighbors),
                patch_truss_impulse_Nms=float(flex.surface_moment_impulse.get(key, 0)),
                success=bool(ev and ev["t"] > 1.01 and frac > 0.70 and outward > 0.075 and err < 0.045),
            )
        )
    result = dict(
        finger_drive_reaction="equal_opposite_at_wrist",
        standoff_m=args.standoff,
        approach_prelude_s=lead,
        controller=args.controller,
        mu_scale=args.mu_scale,pad_material=args.pad_material,
        hz=args.hz,
        grip_N=args.grip,
        offset_m=args.offset,
        plants=plants,
        miss=miss,
        attempts=report,
        events=events,
        ground_contacts=ground_hits,
        full_material=args.full_material,
        maximum_truss_tilt_deg=float(np.rad2deg(flex.max_tilt)),
        rearmed_pairs=rearm.restored,
        confirmed_recontacts=sorted(recontacts),
        active_fruit=len(soft),
        physics_fruit=views["Fruit"].count,
    )
    (output / "report.json").write_text(json.dumps(result, indent=2))
    (output / "contacts.json").write_text(json.dumps(contact_rows))
    np.savez_compressed(output / "measurements.npz", **{p: np.array(a) for p, a in tracked.items()})
    if args.record:
        np.savez_compressed(
            output / "replay.npz",
            times=frame_times,
            poses=frames,
            paths=paths,
            skin=skins,
            soft_keys=list(soft),
            tools=toolposes,
            tool_paths=wrist.prim_paths
            + pads.prim_paths
            + (carriage.prim_paths if args.controller == "compliant" else []),
        )
    print(
        "FINISHED",
        [
            (
                r["target"],
                r["success"],
                r["detach"],
                r["final_bilateral_contact_fraction"],
                r["neighbor_fruit"],
            )
            for r in report
        ],
        flush=True,
    )


try:
    run()
except Exception:
    import sys, traceback

    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
app.close(skip_cleanup=True)
