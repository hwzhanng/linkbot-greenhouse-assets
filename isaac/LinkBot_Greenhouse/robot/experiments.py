"""Cooked shape comparisons, load cells and attached-fruit experiments."""

import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import Gf, PhysxSchema as X, Sdf, Usd, UsdGeom as G, UsdPhysics as P, UsdShade
from omni.physx import get_physx_scene_query_interface


def transform(prim, position, rot=None):
    h = np.eye(4)
    if rot is not None:
        h[:3, :3] = rot
    h[:3, 3] = position
    G.Xformable(prim).MakeMatrixXform().Set(Gf.Matrix4d(*h.T.ravel()))


def geometry(sim, b):
    rows = json.loads((b.HERE.parent / "rebuilt/inventory.json").read_text())["links"]
    cad = str(b.HERE.parent / "rebuilt/surface_geometry.usdc")
    cvx = str(b.HERE.parent / "rebuilt/convex_geometry.usdc")
    clean = Usd.Stage.Open(cad)
    robot = Usd.Stage.Open(b.ASSET)
    paths = {}
    ext = {}
    for i, r in enumerate(rows):
        if r["marker"]:
            continue
        n = r["name"]
        base = np.array([3.0 * i, 0.0, 0.0])
        paths[n] = base
        x = G.Xform.Define(sim.stage, "/World/Ref/" + n)
        x.AddTranslateOp().Set(Gf.Vec3d(*base))
        path = "/Robot/" + n + "/Surface"
        shp = sim.stage.OverridePrim("/World/Ref/" + n + "/Surface")
        shp.GetReferences().AddReference(cad, path)
        reverse = G.Mesh.Define(sim.stage, "/World/Ref/" + n + "/Reverse")
        reverse.GetPrim().GetReferences().AddReference(cad, path)
        indices = np.array(
            G.Mesh(clean.GetPrimAtPath(path)).GetFaceVertexIndicesAttr().Get()
        ).reshape(-1, 3)[:, ::-1]
        from pxr import Vt

        reverse.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(indices.ravel().astype("i"))
        )
        ext[n] = np.asarray(G.Mesh(clean.GetPrimAtPath(path)).GetPointsAttr().Get())
        pos = base + [0.0, 3.0, 0.0]
        root = "/World/Test/" + n
        x = G.Xform.Define(sim.stage, root)
        x.AddTranslateOp().Set(Gf.Vec3d(*pos))
        if n in b.D["pads"]:
            for parent in (n, n + "_pad"):
                for p in robot.GetPrimAtPath("/Robot/" + parent).GetChildren():
                    if p.HasAPI(P.CollisionAPI):
                        sim.stage.OverridePrim(
                            root + "/" + parent + "_" + p.GetName()
                        ).GetReferences().AddReference(b.ASSET, str(p.GetPath()))
        elif n == "base_link":
            x.GetPrim().GetReferences().AddReference(cvx, "/Robot/" + n)
        else:
            info = b.D["physical_parts"][n]
            owner = info["owner"]
            sub = "/Robot/" + owner + ("/" + n if owner != n else "") + "/Colliders"
            x.GetPrim().GetReferences().AddReference(b.ASSET, sub)
    sim.reset()
    sim.step(render=False)
    query = get_physx_scene_query_interface()
    raw = []
    report = {}
    for n, pos in paths.items():
        pts = ext[n]
        report[n] = {}
        orientations = [
            (
                "whole_" + str(i),
                np.eye(3)[i],
                np.eye(3)[(i + 1) % 3],
                np.eye(3)[(i + 2) % 3],
            )
            for i in range(3)
        ]
        if n in b.D["pads"]:
            p = b.D["pads"][n]
            orientations.append(
                ("palmar", *[np.array(p[k]) for k in ("normal", "width", "length")])
            )
        for label, normal, w, l in orientations:
            wv, lv, nv = (pts @ d for d in (w, l, normal))
            count = 25 if label == "palmar" else 12
            for sign in [1] if label == "palmar" else [1, -1]:
                for iu in range(count):
                    for iv in range(count):
                        u, v = (iu + 0.43) / count, (iv + 0.61) / count
                        plane = w * (wv.min() + u * np.ptp(wv)) + l * (
                            lv.min() + v * np.ptp(lv)
                        )
                        origin = plane + normal * (
                            (nv.max() + 0.02) if sign == 1 else (nv.min() - 0.02)
                        )
                        direction = tuple(-sign * normal)
                        dist = float(np.ptp(nv) + 0.05)
                        zone = (
                            "pad_center"
                            if label == "palmar" and 0.25 < u < 0.75 and 0.50 < v < 0.85
                            else "pad_edge"
                            if label == "palmar"
                            else "whole"
                        )
                        for radius in [0.0, 0.0015] if label == "palmar" else [0.0]:
                            hits = []
                            for off in (pos, pos + [0.0, 3.0, 0.0]):
                                start = tuple(origin + off)
                                h = (
                                    query.sweep_sphere_closest(
                                        radius, start, direction, dist, bothSides=True
                                    )
                                    if radius
                                    else query.raycast_closest(
                                        start, direction, dist, bothSides=True
                                    )
                                )
                                hits.append(
                                    float(h["distance"]) if h.get("hit") else -1.0
                                )
                            raw.append((n, zone, radius, label, sign, u, v, *hits))
        for zone in ("pad_center", "pad_edge", "whole"):
            for radius in (0.0, 0.0015):
                run = np.array(
                    [
                        [r[-2], r[-1]]
                        for r in raw
                        if r[0] == n and r[1] == zone and r[2] == radius
                    ]
                )
                if not len(run):
                    continue
                a, p = run.T
                both = (a >= 0) & (p >= 0)
                error = np.abs(a[both] - p[both]) * 1000
                report[n][zone + ("_sweep" if radius else "_ray")] = dict(
                    rays=len(a),
                    common=int(sum(both)),
                    miss=int(sum((a >= 0) & (p < 0))),
                    extra=int(sum((a < 0) & (p >= 0))),
                    p95_mm=float(np.percentile(error, 95)) if len(error) else None,
                    max_mm=float(max(error)) if len(error) else None,
                )
    import csv

    with (b.OUT / "cooked_geometry.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(
            ["link", "zone", "sphere_m", "basis", "sign", "u", "v", "CAD_m", "proxy_m"]
        )
        wr.writerows(raw)
    b.dump("geometry", report)
    print("Cooked geometry", len(report), len(raw), flush=True)


def material(sim, b):
    from fruit_contact import individual, skin_material, finger_material

    stage = sim.stage
    for p in stage.Traverse():
        if p.IsA(P.Scene):
            P.Scene(p).CreateGravityMagnitudeAttr(0.0)
    spec = Usd.Stage.Open(b.ASSET)
    allpads = list(b.D["pads"])
    cases = [(n, "DragonSkin30", f, 1) for n in allpads for f in (2.0, 10.0)]
    cases += [
        (n, mat, f, sgn)
        for n in allpads
        if "index" in n
        for mat in ("DragonSkin30", "SmoothRubber")
        for f in (2.0, 10.0)
        for sgn in (-1, 1)
        if (n, mat, f, sgn) not in cases
    ]
    skin = UsdShade.Material.Define(stage, "/World/Skins/Red")
    profile = individual("Red", "R02-P03/T02.02")
    skin_material(skin.GetPrim(), profile)
    from fruit_interface import author

    author(skin.GetPrim())
    mats = {
        k: finger_material(stage, "/World/Pads/" + k, k)
        for k in ("DragonSkin30", "SmoothRubber")
    }
    for i, (n, mat, force, sgn) in enumerate(cases):
        cell = f"/World/Fixtures/C{i:02d}"
        cfg = b.D["pads"][n]
        normal = np.array(cfg["normal"])
        w = np.array(cfg["width"])
        R = np.array([w, np.cross(normal, w), normal])
        geom = [
            p
            for p in spec.GetPrimAtPath("/Robot/" + n + "_pad").GetChildren()
            if p.HasAPI(P.CollisionAPI)
        ]

        def points(p):
            H = np.array(G.Xformable(p).GetLocalTransformation())
            return np.array(G.Mesh(p).GetPointsAttr().Get()) @ H[:3, :3] + H[3, :3]

        high = max((points(p) @ normal).max() for p in geom)
        world = np.array([0.0, i * 0.2, 0.1])
        root = G.Xform.Define(stage, cell + "/Support").GetPrim()
        P.ArticulationRootAPI.Apply(root)
        solver = X.PhysxArticulationAPI.Apply(root)
        solver.CreateSolverPositionIterationCountAttr(64)
        solver.CreateSolverVelocityIterationCountAttr(4)
        solver.CreateSleepThresholdAttr(0.0)
        pp = G.Xform.Define(stage, cell + "/Support/Base").GetPrim()
        transform(pp, world, R)
        P.RigidBodyAPI.Apply(pp)
        P.MassAPI.Apply(pp).CreateMassAttr(0.1)
        fixed = P.FixedJoint.Define(stage, cell + "/Support/Mount")
        fixed.CreateBody1Rel().SetTargets([pp.GetPath()])
        fixed.CreateLocalPos0Attr(Gf.Vec3f(*world))
        q = Rotation.from_matrix(R).as_quat()
        fixed.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
        pp = G.Xform.Define(stage, cell + "/Support/Pad").GetPrim()
        transform(pp, world, R)
        P.RigidBodyAPI.Apply(pp)
        ma = P.MassAPI.Apply(pp)
        original = P.MassAPI(spec.GetPrimAtPath("/Robot/" + n + "_pad"))
        for get, setter in [
            ("GetMassAttr", "CreateMassAttr"),
            ("GetCenterOfMassAttr", "CreateCenterOfMassAttr"),
            ("GetDiagonalInertiaAttr", "CreateDiagonalInertiaAttr"),
            ("GetPrincipalAxesAttr", "CreatePrincipalAxesAttr"),
        ]:
            getattr(ma, setter)(getattr(original, get)().Get())
        for piece in geom:
            new = stage.OverridePrim(cell + "/Support/Pad/" + piece.GetName())
            new.GetReferences().AddReference(b.ASSET, str(piece.GetPath()))
            UsdShade.MaterialBindingAPI.Apply(new).Bind(
                mats[mat], materialPurpose="physics"
            )
        j = P.PrismaticJoint.Define(stage, cell + "/Support/Spring")
        j.GetPrim().GetReferences().AddReference(
            b.ASSET, "/Robot/Joints/" + n + "_compliance"
        )
        j.CreateBody0Rel().SetTargets([cell + "/Support/Base"])
        j.CreateBody1Rel().SetTargets([cell + "/Support/Pad"])
        slider = G.Xform.Define(stage, cell + "/Slider").GetPrim()
        transform(slider, world + [0, 0, high + 0.0052])
        P.RigidBodyAPI.Apply(slider)
        P.MassAPI.Apply(slider).CreateMassAttr(0.5)
        api = X.PhysxRigidBodyAPI.Apply(slider)
        api.CreateLockedRotAxisAttr(7)
        api.CreateLockedPosAxisAttr(2)
        api.CreateSleepThresholdAttr(0.0)
        api.CreateLinearDampingAttr(0.0)
        api.CreateSolverPositionIterationCountAttr(64)
        api.CreateSolverVelocityIterationCountAttr(4)
        X.PhysxContactReportAPI.Apply(slider).CreateThresholdAttr(0.0)
        plate = G.Cube.Define(stage, cell + "/Slider/Platen")
        plate.CreateSizeAttr(1.0)
        plate.AddScaleOp().Set(Gf.Vec3f(0.70, 0.12, 0.010))
        P.CollisionAPI.Apply(plate.GetPrim())
        ca = X.PhysxCollisionAPI.Apply(plate.GetPrim())
        ca.CreateContactOffsetAttr(0.0001)
        ca.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(
            skin, materialPurpose="physics"
        )
    sim.reset()
    sv = sim.physics_sim_view
    carrier = sv.create_rigid_body_view("/World/Fixtures/C*/Slider")
    pads = sv.create_rigid_body_view("/World/Fixtures/C*/Support/Pad")
    sensor = sv.create_rigid_contact_view("/World/Fixtures/C*/Slider")
    car_paths = [p.rsplit("/", 1)[0] for p in carrier.prim_paths]
    po = [pads.prim_paths.index(p + "/Support/Pad") for p in car_paths]
    so = [sensor.sensor_paths.index(p + "/Slider") for p in car_paths]
    order = [int(p.split("/C")[-1]) for p in car_paths]
    cases = [cases[i] for i in order]
    N = len(cases)
    idx = torch.arange(N, dtype=torch.int32)
    force = np.array([c[2] for c in cases])
    sgn = np.array([c[3] for c in cases])
    on = np.zeros(N, bool)
    onset = np.zeros(N)
    at = np.full(N, 99.0)
    trace = []
    rest = carrier.get_transforms()[:, 0].numpy().copy()
    rate = float(os.environ.get("LINKBOT_DRAG_RATE", ".45"))
    hold_end = max(3.10, 0.6 + 1.45 / rate + 0.5)
    for step in range(round((hold_end + 0.65) * b.args.hz)):
        t = step * b.DT
        normal = force * np.interp(
            t, [0, 0.22, hold_end, hold_end + 0.30], [0.0, 1.0, 1.0, 0.0]
        )
        drag = np.maximum(t - 0.60, 0.0) * rate * force
        was = on.copy()
        cv = carrier.get_velocities().clone()
        before = 0.5 * cv[:, 0].numpy().copy()
        if any(was):
            cv[was, 0] = torch.tensor(0.15 * sgn[was], dtype=torch.float32)
            carrier.set_velocities(
                cv, torch.tensor(np.flatnonzero(was), dtype=torch.int32)
            )
            before[was] = 0.5 * 0.15 * sgn[was]
        f = torch.zeros((N, 3))
        f[:, 2] = torch.tensor(-normal)
        f[:, 0] = torch.tensor(np.where(was, 0.0, sgn * drag))
        carrier.apply_forces(f, idx, True)
        sim.step(render=False)
        cx = carrier.get_transforms().numpy()
        px = pads.get_transforms().numpy()[po]
        vx = carrier.get_velocities()[:, 0].numpy()
        reaction = sensor.get_net_contact_forces(b.DT).numpy()[so]
        fn = np.abs(reaction[:, 2])
        if step == round(0.56 * b.args.hz):
            rest = cx[:, 0].copy()
        new = (
            (~on)
            & (t > 0.60)
            & ((cx[:, 0] - rest) * sgn > 0.00006)
            & (vx * sgn > 0.002)
        )
        onset[new] = drag[new] / np.maximum(fn[new], 1.0e-8)
        at[new] = t
        on |= new
        current = 0.5 * vx
        friction = sgn * (f[:, 0].numpy() - (current - before) / b.DT)
        trace.append(
            np.array(
                [
                    np.full(N, t),
                    normal,
                    fn,
                    (0.1 - px[:, 2]) * 1000,
                    drag,
                    friction,
                    vx,
                    was,
                ]
            ).T
        )
    a = np.array(trace)
    out = []
    for i, (n, mat, force, sgn) in enumerate(cases):
        tt = a[:, i, 0]
        sel = (tt > 0.40) & (tt < 0.57)
        move = (tt > at[i] + 0.12) & (tt < at[i] + 0.42)
        ms, mk = profile.pair(mat)
        out.append(
            dict(
                link=n,
                material=mat,
                N=force,
                direction=sgn,
                normal_N=float(a[sel, i, 2].mean()),
                delta_mm=float(a[sel, i, 3].mean()),
                predicted_mm=1000 * force / b.D["pad_spring_N_m"],
                static=float(onset[i]) if on[i] else None,
                kinetic=float(
                    np.mean(a[move, i, 5] / np.maximum(a[move, i, 2], 1.0e-6))
                )
                if any(move)
                else None,
                expected_static=ms,
                expected_kinetic=mk,
                unloaded_mm=float(a[-20:, i, 3].mean()),
            )
        )
    from material_reduction import load_cell_windows

    load_cell_windows(out, a, b.args.hz)
    tag = "material" + str(b.args.hz)
    np.savez_compressed(b.OUT / (tag + ".npz"), trace=a)
    b.dump(tag, out)
    print("Pad compression and slip tests", len(out), flush=True)


def workcell(stage):
    from greenhouse_robot import load_greenhouse
    from fruit_interface import canopy

    load_greenhouse(stage, "R02-P03")
    canopy(stage)


def crop(sim, b):
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools
    from hand_greenhouse import CanopyInteraction
    from motion import plan
    import resource, subprocess

    records = json.loads((b.CROP / "build/canopy_organs.json").read_text())
    motion = plan(b)
    b.dump("motion", motion)
    print("chosen mount", motion["mount_yaw_deg"], motion["mount_screen"], flush=True)
    stage = sim.stage
    workcell(stage)
    from substrate import check_substrates

    substrates = check_substrates(stage, "/World/Crop/Context")
    base = np.array(motion["base"])
    x = b.ref(stage, "/World/Robot")
    x.AddTranslateOp().Set(Gf.Vec3d(*base))
    x.AddRotateZOp().Set(motion["mount_yaw_deg"])
    tag = b.args.mode + str(b.args.hz)
    control = b.args.mode == "control"
    # Same mounted robot pose, drives and canopy state in both conditions.
    if control:
        group = P.CollisionGroup.Define(stage, "/World/Robot/ControlGroup")
        group.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget("/World/Robot")
        plantgroup = P.CollisionGroup.Define(
            stage, "/World/Crop/HandMaterials/ControlGroup"
        )
        plantgroup.GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(
            "/World/Crop"
        )
        group.CreateFilteredGroupsRel().AddTarget(plantgroup.GetPath())
    if b.args.duration != 5.8:
        tag = "diagnostic" + tag
    wp = motion["waypoints"]

    def cmd(t):
        i = min(max(np.searchsorted([a for a, _ in wp], t) - 1, 0), len(wp) - 2)
        a, l = wp[i]
        z, r = wp[i + 1]
        u = np.clip((t - a) / (z - a), 0, 1)
        u = u * u * (3 - 2 * u)
        qs = {k: (1 - u) * l[k] + u * r[k] for k in l}
        for k, v in b.J.items():
            m = v["mimic"]
            if m:
                qs[k] = qs.get(m["joint"], b.J[m["joint"]]["home_rad"]) * float(
                    m["multiplier"]
                ) + float(m["offset"])
        return qs

    q0 = cmd(0.0)
    for n, val in q0.items():
        prim = stage.GetPrimAtPath("/World/Robot/Joints/" + n)
        prim.GetAttribute("state:angular:physics:position").Set(float(np.degrees(val)))
        drive = P.DriveAPI(prim, "angular")
        if drive:
            drive.CreateTargetPositionAttr(float(np.degrees(val)))
    sim.reset()
    sv = sim.physics_sim_view
    v = sv.create_articulation_view("/World/Robot")
    meta = v.shared_metatype
    links = list(meta.link_names)
    names = list(meta.dof_names)
    coupled = CanopyInteraction(sim)
    fc = coupled.fracture
    key = min(
        fc.keys,
        key=lambda k: np.linalg.norm(
            np.array(records[k]["center"]) - motion["proposal"]["center"]
        ),
    )
    fidx = fc.keys.index(key)
    target_id = records[key]["id"]
    site = records[key]["plant"]
    paths = {
        p: sv.create_rigid_body_view("/World/Crop/Context/Sim" + p + "/*")
        for p in ("Fruit", "Leaf", "Truss", "Branch", "Pedicel")
    }
    shell = sv.create_rigid_body_view("/World/Crop/SoftFruit/" + key + "/Patch*")
    byactor = {
        PhysicsSchemaTools.sdfPathToInt(Sdf.Path("/World/Robot/" + n)): n for n in links
    }
    objects = {}
    for view in paths.values():
        for p in view.prim_paths:
            objects[PhysicsSchemaTools.sdfPathToInt(Sdf.Path(p))] = p.split("/")[-1]
    for k in fc.keys:
        for i in range(26):
            objects[
                PhysicsSchemaTools.sdfPathToInt(
                    Sdf.Path(f"/World/Crop/SoftFruit/{k}/Patch{i:02d}")
                )
            ] = k
    events = []
    active = {}
    step = 0
    floor = []
    station_steps = {}
    anchor_only_headers = 0
    accum = {}

    def contacts(headers, data, anchors):
        nonlocal anchor_only_headers
        for h in headers:
            if not h.num_contact_data and not h.num_friction_anchors_data:
                continue
            for a, other, sign in [(h.actor0, h.actor1, 1), (h.actor1, h.actor0, -1)]:
                n = byactor.get(a)
                k = objects.get(other)
                if n and k:
                    count = h.num_contact_data
                    raw = data[h.contact_data_offset : h.contact_data_offset + count]
                    ir = (
                        np.array([p.impulse for p in raw], dtype=float).reshape(-1, 3)
                        * sign
                    )
                    shear = anchors[
                        h.friction_anchors_offset : h.friction_anchors_offset
                        + h.num_friction_anchors_data
                    ]
                    tangent = (
                        np.array([a.impulse for a in shear], dtype=float).reshape(-1, 3)
                        * sign
                    )
                    tang = np.linalg.norm(tangent, axis=1).sum()
                    strengths = np.array([np.linalg.norm(imp) for imp in ir])
                    tot = strengths.sum()
                    if tot < 1.0e-9:
                        if tang < 1.0e-9:
                            continue
                        anchor_only_headers += 1
                        point = np.average(
                            [a.position for a in shear],
                            weights=np.linalg.norm(tangent, axis=1),
                            axis=0,
                        )
                        position_weight = tang
                    else:
                        point = np.average(
                            [p.position for p in raw], weights=strengths, axis=0
                        )
                        position_weight = tot
                    normal = sum(abs(np.dot(imp, p.normal)) for imp, p in zip(ir, raw))
                    record = accum.setdefault((n, k), np.zeros(12))
                    record[:3] += point * position_weight
                    record[3] += position_weight
                    record[4] += normal
                    record[5] += tang
                    record[6:9] += ir.sum(0)
                    record[9:] += tangent.sum(0)
                    active[k] = active.get(k, 0.0) + tot
                elif (
                    objects.get(a) == key
                    and other not in byactor
                    and other not in objects
                ):
                    shape = h.collider1 if a == h.actor0 else h.collider0
                    path = str(PhysicsSchemaTools.intToSdfPath(shape))
                    if any(s in path for s in ("Floor_", "slab", "aisle", "trough")):
                        if path not in floor:
                            floor.append(path)
                        raw = data[
                            h.contact_data_offset : h.contact_data_offset
                            + h.num_contact_data
                        ]
                        total = sum(abs(np.dot(p.impulse, p.normal)) for p in raw)
                        by_step = station_steps.setdefault(path, {})
                        by_step[step] = by_step.get(step, 0.0) + total

    _contact_subscription = (
        get_physx_simulation_interface().subscribe_full_contact_report_events(contacts)
    )
    tgrid = []
    poses = []
    canopy = {p: [] for p in paths}
    qs = []
    incoming = []
    patch = []
    tw = []
    stem_gap_load = []
    timing = []
    act = []
    lost = None

    def memory():
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
        )
        return dict(
            rss_max_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            process_gpu=next(
                (
                    line.split(",")[-1].strip()
                    for line in out.stdout.splitlines()
                    if line.split(",")[0].strip() == str(os.getpid())
                ),
                None,
            ),
        )

    replay = None
    if control:
        source = b.OUT / ("crop" + str(b.args.hz) + ".npz")
        with np.load(source) as stored:
            if list(stored["names"]) != names:
                raise ValueError("Reference joint ordering changed")
            replay = stored["full_command"].copy()
        if len(replay) != round(b.args.duration * b.args.hz):
            raise ValueError("Reference control duration differs")
    before = memory()
    correction = np.zeros(3)
    sensed = np.zeros(2)
    arm_ids = [names.index("R" + str(i) + "_Joint") for i in range(1, 8)]
    hand_id = links.index("right_hand_base_link")
    thumb_normal = np.array(motion["thumb_normal_palm"])
    correction_trace = []
    offset = np.zeros(7)
    full_commands = []
    requested_commands = []
    joint_efforts = []
    qdot_samples = []
    native_drive_settings = {
        k: b.values(getattr(v, "get_dof_" + k)())[0]
        for k in ("stiffnesses", "dampings", "max_forces")
    }
    native_limits = v.get_dof_limits()
    limit_grip = os.environ.get("LINKBOT_TACTILE_LIMIT") == "1"
    trigger = None
    retreat_start = None
    last_force = np.zeros(2)
    tactile_samples = []
    from tactile_center import SphereTracker

    tactile_center = (
        SphereTracker(motion["proposal"]["center"], motion["proposal"]["radius"])
        if os.environ.get("LINKBOT_TACTILE_CENTER") == "1"
        else None
    )
    centering_history = []
    finger_indices = [
        [
            names.index(n)
            for n in names
            if n.startswith("right_hand_" + digit + "_joint")
            and n in b.J
            and not b.J[n]["mimic"]
        ]
        for digit in ("thumb", "index")
    ]
    finger_links = [
        links.index("right_hand_thumb_link4_pad"),
        links.index("right_hand_index_link3_pad"),
    ]
    finger_axis = [
        np.array(b.D["pads"][name]["normal"])
        for name in ("right_hand_thumb_link4", "right_hand_index_link3")
    ]
    relief = [np.zeros(len(ix)) for ix in finger_indices]

    print(
        "Running",
        tag,
        "base",
        b.values(v.get_link_transforms())[0, links.index("base_link"), :3],
        flush=True,
    )
    for step in range(round(b.args.duration * b.args.hz)):
        if step % b.args.hz == 0:
            print("physics time", step * b.DT, flush=True)
        t = step * b.DT
        if limit_grip and trigger is None and max(last_force) > 14:
            trigger = t
            retreat_start = cmd(t)
        path_time = (
            t if trigger is None else max(0.0, min(trigger, 1.85) - 1.3 * (t - trigger))
        )
        q = cmd(path_time)
        if trigger is not None:
            blend = min((t - trigger) / 0.16, 1.0)
            opened = cmd(0.0)
            for k in q:
                goal = opened[k] if k.startswith("right_hand") else q[k]
                q[k] = (1 - blend) * retreat_start[k] + blend * goal
        target = torch.tensor(
            [[q.get(n, b.J.get(n, {}).get("home_rad", 0.0)) for n in names]],
            dtype=torch.float32,
        )
        if limit_grip and trigger is None and step % max(1, b.args.hz // 120) == 0:
            stiffness_window = 1 / 120
            jacobian = b.values(v.get_jacobians())[0]
            pose = b.values(v.get_link_transforms())[0]
            for digit, (joints, li, normal) in enumerate(
                zip(finger_indices, finger_links, finger_axis)
            ):
                if last_force[digit] < 0.3 and not np.any(relief[digit]):
                    continue
                direction = Rotation.from_quat(pose[li, 3:]).apply(normal)
                rate = float(np.clip((last_force[digit] - 3.0) * 0.012, -0.008, 0.16))
                j = jacobian[li - 1, :3][:, joints]
                tangent = direction @ j
                relief[digit] = np.clip(
                    relief[digit]
                    - tangent
                    * rate
                    * stiffness_window
                    / (tangent @ tangent + 0.000025),
                    -0.45,
                    0.45,
                )
        if limit_grip and trigger is None:
            for i, joints in enumerate(finger_indices):
                target[0, joints] += torch.from_numpy(relief[i].astype("f"))
        if trigger is not None:
            correction *= np.exp(-b.DT / 0.08)
            offset *= np.exp(-b.DT / 0.08)
        if tactile_center is not None and 1.35 < t < 3.25:
            pose = b.values(v.get_link_transforms())[0, hand_id]
            palm_center = pose[:3] + Rotation.from_quat(pose[3:]).apply(
                motion["contact_center_palm"]
            )
            correction += b.DT * tactile_center.correction_rate(palm_center, t)
            correction *= min(1.0, 0.06 / max(np.linalg.norm(correction), 1.0e-9))
        elif 1.45 < t < 3.35 and trigger is None:
            # Use only distal pressure and encoders. Both fingers can back-drive.
            hr = Rotation.from_quat(b.values(v.get_link_transforms())[0, hand_id, 3:])
            imbalance = np.clip((sensed[1] - sensed[0]) / 2.0, -1.0, 1.0)
            correction += hr.apply(thumb_normal) * imbalance * 0.038 * b.DT
            correction *= min(1.0, 0.040 / max(np.linalg.norm(correction), 1e-9))
        if step % max(1, b.args.hz // 30) == 0 and np.linalg.norm(correction) > 1.0e-6:
            jac = b.values(v.get_jacobians())[0, hand_id - 1][:, arm_ids]
            twist = np.r_[correction, [0.0, 0.0, 0.0]]
            offset = jac.T @ np.linalg.solve(jac @ jac.T + 0.001 * np.eye(6), twist)
        target[0, arm_ids] += torch.from_numpy(offset.astype("f"))
        g = v.get_gravity_compensation_forces()
        for k in (
            "R1_Joint",
            "R2_Joint",
            "R3_Joint",
            "R4_Joint",
            "R5_Joint",
            "R6_Joint",
            "R7_Joint",
        ):
            i = names.index(k)
            target[0, i] += g[0, i] / b.J[k]["stiffness_nm_rad"]
        if replay is not None:
            target = torch.from_numpy(replay[step : step + 1].copy())
        requested_commands.append(b.values(target)[0])
        target = target.clamp(native_limits[:, :, 0], native_limits[:, :, 1])
        full_commands.append(b.values(target)[0])
        v.set_dof_position_targets(target, b.IDX)
        ts = time.perf_counter()
        coupled.step()
        timing.append(time.perf_counter() - ts)
        vv = b.values(v.get_dof_velocities())[0]
        if not np.isfinite(vv).all() or max(abs(vv)) > 130:
            b.dump(
                tag + "_divergence",
                dict(
                    step=step,
                    time=t,
                    largest=[(names[i], str(vv[i])) for i in np.argsort(abs(vv))[-8:]],
                    recent=events[-50:],
                ),
            )
            raise RuntimeError(f"Invalid robot velocity at {t:.5f} s")
        if step in (0, 1, 4, 12, 36, 72, 160) or step % 240 == 0:
            qv = b.values(v.get_dof_velocities())[0]
            print(
                "load",
                step,
                "peak speed",
                float(np.max(abs(qv))),
                "pairs",
                len(accum),
                "largest Ns",
                sorted(active.items(), key=lambda x: -x[1])[:2],
                flush=True,
            )
        for (n, k), rd in accum.items():
            events.append(
                [
                    step,
                    n,
                    k,
                    *(rd[:3] / max(rd[3], 1e-18)),
                    *(rd[4:6] / b.DT),
                    *((rd[6:9] + rd[9:]) / b.DT),
                    *(rd[9:] / b.DT),
                ]
            )
        if step == 0:
            print(
                "initial contact",
                [
                    (
                        n,
                        k,
                        round(float(rd[4] / b.DT), 2),
                        np.round(rd[:3] / rd[3], 3).tolist(),
                    )
                    for (n, k), rd in accum.items()
                ],
                flush=True,
            )
        loads = np.array(
            [
                sum(rd[4] for (n, k), rd in accum.items() if n == finger) / b.DT
                for finger in (
                    "right_hand_thumb_link4_pad",
                    "right_hand_index_link3_pad",
                )
            ]
        )
        sensed += (1 - np.exp(-b.DT / 0.035)) * (loads - sensed)
        if limit_grip:
            last_force += (1 - np.exp(-b.DT / 0.008)) * (loads - last_force)
            tactile_samples.append(np.r_[last_force, trigger is not None])
        if tactile_center is not None:
            cells = [
                (rd[:3] / rd[3], rd[4] / b.DT, rd[6:9])
                for (finger, _), rd in accum.items()
                if finger
                in (
                    "right_hand_index_link3_pad",
                    "right_hand_thumb_link4_pad",
                    "right_hand_middle_link3_pad",
                    "right_hand_ring_link3_pad",
                )
            ]
            if 1.20 < t < 3.25:
                tactile_center.update(cells, b.DT, t)
            if step % max(1, b.args.hz // 60) == 0:
                centering_history.append(
                    np.r_[t, tactile_center.center, correction, tactile_center.samples]
                )
        accum.clear()
        if not fc.active[fidx] and lost is None:
            lost = t
        if step % max(1, b.args.hz // 60) == 0:
            correction_trace.append(np.r_[correction, sensed])
            tgrid.append(t)
            poses.append(b.values(v.get_link_transforms())[0])
            qs.append(b.values(v.get_dof_positions())[0])
            joint_efforts.append(b.values(v.get_dof_projected_joint_forces())[0])
            qdot_samples.append(vv.copy())
            incoming.append(
                b.values(v.get_link_incoming_joint_force())[
                    0, links.index("right_hand_base_link")
                ]
            )
            patch.append(b.values(shell.get_transforms()))
            for p, view in paths.items():
                canopy[p].append(b.values(view.get_transforms()))
            stem_gap_load.append(float(fc.last_tension[fidx]))
            tw.append(
                [
                    float(fc.twist[fidx]),
                    float(fc.last_tension[fidx]) if fc.active[fidx] else 0.0,
                    bool(fc.active[fidx]),
                ]
            )
            act.append(b.values(target)[0])
            assert (
                np.isfinite(poses[-1]).all() and np.isfinite(canopy["Fruit"][-1]).all()
            ), ("diverged", t)
    import csv

    with (b.OUT / (tag + "_contacts.csv")).open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "link",
                "organ",
                "x",
                "y",
                "z",
                "normal_N",
                "tangent_N",
                "Fx",
                "Fy",
                "Fz",
                "tangent_Fx",
                "tangent_Fy",
                "tangent_Fz",
            ]
        )
        w.writerows(events)
    np.savez_compressed(
        b.OUT / (tag + ".npz"),
        t=tgrid,
        links=links,
        poses=poses,
        q=qs,
        command=act,
        names=names,
        wrist_wrench=incoming,
        patch=patch,
        patch_paths=shell.prim_paths,
        stem=tw,
        stem_gap_equivalent_N=stem_gap_load,
        feedback=correction_trace,
        tactile_protection=np.asarray(tactile_samples),
        tactile_center_estimate=np.asarray(centering_history),
        full_command=full_commands,
        requested_command=requested_commands,
        dof_limits=b.values(native_limits)[0],
        projected_joint_reaction=joint_efforts,
        qdot=qdot_samples,
        **native_drive_settings,
        **canopy,
        **{p + "_paths": v.prim_paths for p, v in paths.items()},
    )
    fruit_idx = paths["Fruit"].prim_paths.index("/World/Crop/Context/SimFruit/" + key)
    report = dict(
        asset_sha256=__import__("hashlib")
        .sha256(Path(b.ASSET).read_bytes())
        .hexdigest(),
        substrate_materials=substrates,
        greenhouse_contact_sha256=__import__("hashlib")
        .sha256((b.CROP / "scenes/harvest_contact.usdc").read_bytes())
        .hexdigest(),
        solver=os.environ.get("LINKBOT_SOLVER", "1"),
        site=site,
        fruit_count=len(fc.keys),
        target=key,
        id=target_id,
        hz=b.args.hz,
        steps=len(timing),
        filtered_control=control,
        tactile_force_control=limit_grip,
        tactile_sphere_tracking=tactile_center is not None,
        fruit_contact_stiffness_N_m=float(
            os.environ.get("LINKBOT_CONTACT_STIFFNESS", "0")
        ),
        force_retreat_at_s=trigger,
        measured_detection=motion["proposal"],
        detached_at_s=lost,
        fractures=fc.failure,
        ground_contacts=floor,
        ground_contact_intervals={
            p: {
                "first_s": min(events) / b.args.hz,
                "last_s": max(events) / b.args.hz,
                "normal_impulse_Ns": sum(events.values()),
                "last_hold_window_Ns": sum(
                    j
                    for frame, j in events.items()
                    if 4.90 <= frame / b.args.hz <= 5.12
                ),
            }
            for p, events in station_steps.items()
        },
        shear_only_reports=anchor_only_headers,
        actor_impulses_Ns=active,
        target_surface_torque_impulse_Nms=coupled.flexure.surface_moment_impulse.get(
            key, 0.0
        ),
        target_friction_moment_impulse_Nms=coupled.flexure.surface_friction_moment.get(
            key, 0.0
        ),
        rearmed=coupled.recontact.restored,
        first_fruit_xyz=canopy["Fruit"][0][fruit_idx, :3].tolist(),
        last_fruit_xyz=canopy["Fruit"][-1][fruit_idx, :3].tolist(),
        peak_target_displacement_mm=float(
            np.linalg.norm(
                np.array(canopy["Fruit"])[:, fruit_idx, :3]
                - canopy["Fruit"][0][fruit_idx, :3],
                axis=1,
            ).max()
            * 1000
        ),
        physics_steps_s=1 / np.mean(timing),
        physics_p95_ms=float(np.percentile(timing, 95) * 1000),
        memory_start=before,
        memory_end=memory(),
        contact_rows=len(events),
    )
    b.dump(tag, report)
    coupled.close()
    print(tag, target_id, lost, len(events), flush=True)


def fit_home(sim, b):
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    b.ref(sim.stage, "/World/Robot")
    sim.reset()
    v = sim.physics_sim_view.create_articulation_view("/World/Robot")
    names = list(v.shared_metatype.dof_names)
    rng = np.random.default_rng(1304)
    hits = {}

    def report(heads, data):
        for h in heads:
            if not h.num_contact_data:
                continue
            pair = tuple(
                sorted(
                    str(PhysicsSchemaTools.intToSdfPath(a)).split("/")[-1]
                    for a in (h.actor0, h.actor1)
                )
            )
            dd = min(
                x.separation
                for x in data[
                    h.contact_data_offset : h.contact_data_offset + h.num_contact_data
                ]
            )
            hits[pair] = min(hits.get(pair, 1.0), dd)

    _contact_subscription = (
        get_physx_simulation_interface().subscribe_contact_report_events(report)
    )
    best = {}
    samples = []
    for i in range(180):
        q = np.zeros(len(names))
        for side in ("left", "right"):
            flex = rng.uniform(0.06, 0.95)
            mid = rng.uniform(0.12, 0.65)
            spread = rng.uniform(-0.06, 0.06)
            for k, p in b.J.items():
                if not k.startswith(side):
                    continue
                value = (
                    spread
                    if k.endswith("joint0")
                    else flex
                    if k.endswith("joint1")
                    else mid
                )
                if "thumb" in k:
                    value = rng.uniform(p["lower_rad"] + 0.01, p["upper_rad"] - 0.01)
                q[names.index(k)] = np.clip(value, p["lower_rad"], p["upper_rad"])
        for k, p in b.J.items():
            if m := p["mimic"]:
                q[names.index(k)] = float(m["multiplier"]) * q[
                    names.index(m["joint"])
                ] + float(m["offset"])
        u = torch.tensor(q[None], dtype=torch.float32)
        v.set_dof_positions(u, b.IDX)
        v.set_dof_velocities(torch.zeros_like(u), b.IDX)
        v.set_dof_position_targets(u, b.IDX)
        hits.clear()
        sim.step(render=False)
        entry = {k: float(q[names.index(k)]) for k in b.J}
        for side in ("left", "right"):
            pairs = {str(k): d for k, d in hits.items() if side in " ".join(k)}
            score = (
                sum(d < -0.00005 for d in pairs.values()),
                len(pairs),
                -min(pairs.values(), default=0.0),
                sum(abs(a) for n, a in entry.items() if n.startswith(side)),
            )
            if side not in best or score < best[side][0]:
                best[side] = (
                    score,
                    {k: a for k, a in entry.items() if k.startswith(side)},
                    pairs,
                )
        samples.append([i, len(hits), min(hits.values(), default=0.0)])
    b.dump("bind_search", dict(best=best, samples=samples))
    print("bind search", [(s, v[0]) for s, v in best.items()], flush=True)


def balance(sim, b):
    # A calibrated one-axis instrument. All tested right-arm masses are individual
    # native rigid links fixed at known postures, retaining their final inertial frames.
    stage = sim.stage
    src = Usd.Stage.Open(b.ASSET)
    inv = json.loads((b.HERE.parent / "rebuilt/inventory.json").read_text())
    jp = inv["source_joint_map"]
    zero = {r["name"]: np.array(r["pose"]) for r in inv["links"]}
    cases = []

    def frame(path, h):
        prim = G.Xform.Define(stage, path).GetPrim()
        transform(prim, h[:3, 3], h[:3, :3])
        return prim

    def quat(rot):
        q = Rotation.from_matrix(rot).as_quat()
        return Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3])))

    def fixed(path, p, c, h):
        j = P.FixedJoint.Define(stage, path)
        if p:
            j.CreateBody0Rel().SetTargets([p])
        j.CreateBody1Rel().SetTargets([c])
        j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, h[:3, 3])))
        j.CreateLocalRot0Attr(quat(h[:3, :3]))
        return j

    for posture, (a1, a4) in enumerate([(0.0, 0.0), (-1.0, 0.4), (0.65, -1.25)]):
        for ballast in (0.0, 0.5):
            path = "/World/Instruments/B" + str(len(cases))
            rp = G.Xform.Define(stage, path).GetPrim()
            P.ArticulationRootAPI.Apply(rp)
            pos = np.array([len(cases) * 3.0, 0.0, 1.0])
            h = np.eye(4)
            h[:3, 3] = pos
            prim = frame(path + "/Base", h)
            P.RigidBodyAPI.Apply(prim)
            P.MassAPI.Apply(prim).CreateMassAttr(0.1)
            fixed(path + "/Mount", "", path + "/Base", h)
            hub = frame(path + "/Hub", h)
            P.RigidBodyAPI.Apply(hub)
            ma = P.MassAPI.Apply(hub)
            ma.CreateMassAttr(0.001)
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0e-7))
            ma.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
            hinge = P.RevoluteJoint.Define(stage, path + "/Hinge")
            hinge.CreateBody0Rel().SetTargets([path + "/Base"])
            hinge.CreateBody1Rel().SetTargets([path + "/Hub"])
            hinge.CreateAxisAttr("Y")
            drive = P.DriveAPI.Apply(hinge.GetPrim(), "angular")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(float(np.radians(60000.0)))
            drive.CreateDampingAttr(float(np.radians(450.0)))
            drive.CreateMaxForceAttr(1e4)
            plate = frame(path + "/SensingPlate", h)
            P.RigidBodyAPI.Apply(plate)
            pm = P.MassAPI.Apply(plate)
            pm.CreateMassAttr(0.001)
            pm.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
            pm.CreateDiagonalInertiaAttr(Gf.Vec3f(1.0e-7))
            fixed(path + "/LoadCell", path + "/Hub", path + "/SensingPlate", np.eye(4))
            pose = {"base_link": np.eye(4)}
            from motion import depth

            for n, j in sorted(jp.items(), key=lambda x: depth(x[1]["child"], jp)):
                if not j["child"].startswith(("R", "right_")):
                    continue
                rel = np.linalg.inv(zero[j["parent"]]) @ zero[j["child"]]
                if j["type"] == "revolute":
                    q = (
                        a1
                        if n == "R1_Joint"
                        else a4
                        if n == "R4_Joint"
                        else b.J[n]["home_rad"]
                    )
                    axis = np.fromstring(j["axis"], sep=" ")
                    rel[:3, :3] = (
                        rel[:3, :3] @ Rotation.from_rotvec(axis * q).as_matrix()
                    )
                pose[j["child"]] = pose[j["parent"]] @ rel
            anchor = pose["R1_Link"][:3, 3].copy()
            massxyz = []
            inertia = 2e-7
            for n, r in b.D["rigid_bodies"].items():
                if not n.startswith(("R", "right_")):
                    continue
                H = pose[n.removesuffix("_pad")].copy()
                H[:3, 3] -= anchor
                world = H.copy()
                world[:3, 3] += pos
                actor = frame(path + "/" + n, world)
                P.RigidBodyAPI.Apply(actor)
                massapi = P.MassAPI.Apply(actor)
                original = P.MassAPI(src.GetPrimAtPath("/Robot/" + n))
                for getter, setter in [
                    ("GetMassAttr", "CreateMassAttr"),
                    ("GetCenterOfMassAttr", "CreateCenterOfMassAttr"),
                    ("GetDiagonalInertiaAttr", "CreateDiagonalInertiaAttr"),
                    ("GetPrincipalAxesAttr", "CreatePrincipalAxesAttr"),
                ]:
                    getattr(massapi, setter)(getattr(original, getter)().Get())
                fixed(path + "/Weld_" + n, path + "/SensingPlate", path + "/" + n, H)
                c = H[:3, :3] @ r["com"] + H[:3, 3]
                m = r["mass"]
                massxyz.append((m, c))
                tensor = H[:3, :3] @ r["inertia"] @ H[:3, :3].T
                inertia += tensor[1, 1] + m * (c[0] ** 2 + c[2] ** 2)
            if ballast:
                H = pose["R7_Link"].copy()
                H[:3, 3] -= anchor
                H[:3, 3] += H[:3, :3] @ np.array([0.04, 0.02, -0.10])
                c = H[:3, 3].copy()
                world = H.copy()
                world[:3, 3] += pos
                obj = frame(path + "/CalibrationMass", world)
                P.RigidBodyAPI.Apply(obj)
                ma = P.MassAPI.Apply(obj)
                ma.CreateMassAttr(ballast)
                ma.CreateDiagonalInertiaAttr(Gf.Vec3f(0.4 * ballast * 0.01**2))
                ma.CreateCenterOfMassAttr(Gf.Vec3f(0.0))
                fixed(
                    path + "/LoadMount",
                    path + "/SensingPlate",
                    path + "/CalibrationMass",
                    H,
                )
                massxyz.append((ballast, c))
                inertia += ballast * (c[0] ** 2 + c[2] ** 2) + 0.4 * ballast * 0.01**2
            cases.append((path, massxyz, inertia, posture, ballast))
    sim.reset()
    views = [sim.physics_sim_view.create_articulation_view(p) for p, *_ in cases]
    raw = []
    for it in range(round(0.55 * b.args.hz)):
        sim.step(render=False)
        raw.append(
            [
                [
                    float(v.get_dof_positions()[0, 0]),
                    float(v.get_dof_velocities()[0, 0]),
                    float(v.get_dof_projected_joint_forces()[0, 0]),
                    float(
                        v.get_link_incoming_joint_force()[
                            0,
                            list(v.shared_metatype.link_names).index("SensingPlate"),
                            4,
                        ]
                    ),
                ]
                for v in views
            ]
        )
    raw = np.array(raw)
    out = []
    for i, ((_, ms, I, posture, ballast), v) in enumerate(zip(cases, views)):
        q, vel, proj, tau = raw[-30:, i, :].mean(0)
        rot = Rotation.from_euler("y", q)
        prediction = -9.81 * sum(m * rot.apply(c)[0] for m, c in ms)
        v.set_disable_gravities(torch.ones_like(v.get_disable_gravities()), b.IDX)
        v.set_dof_stiffnesses(torch.zeros_like(v.get_dof_stiffnesses()), b.IDX)
        v.set_dof_dampings(torch.zeros_like(v.get_dof_dampings()), b.IDX)
        out.append(
            dict(
                posture=posture,
                ballast_kg=ballast,
                angle=q,
                velocity=vel,
                fixed_joint_tensor_Nm=tau,
                free_axis_projection_Nm=proj,
                observed_Nm=-q * 60000 - vel * 450,
                predicted_Nm=prediction,
                axis_inertia_kg_m2=I,
            )
        )
    for direction in (1, -1):
        for v in views:
            z = torch.zeros((1, 1))
            v.set_dof_positions(z, b.IDX)
            v.set_dof_velocities(z, b.IDX)
            v.set_dof_actuation_forces(torch.full((1, 1), float(direction)), b.IDX)
        sim.step(render=False)
        for r, v in zip(out, views):
            r["alpha_" + str(direction)] = float(v.get_dof_velocities()[0, 0]) / b.DT
    for r in out:
        r["observed_axis_inertia_kg_m2"] = 2 / (r["alpha_1"] - r["alpha_-1"])
    for r, v in zip(out, views):
        v.set_disable_gravities(torch.zeros_like(v.get_disable_gravities()), b.IDX)
        z = torch.zeros((1, 1))
        v.set_dof_positions(torch.full((1, 1), float(r["angle"])), b.IDX)
        v.set_dof_velocities(z, b.IDX)
        v.set_dof_actuation_forces(z, b.IDX)
    sim.step(render=False)
    for r, v in zip(out, views):
        acc = float(v.get_dof_velocities()[0, 0]) / b.DT
        r["free_gravity_accel_rad_s2"] = acc
        r["free_gravity_holding_torque_Nm"] = -acc * r["observed_axis_inertia_kg_m2"]
    np.savez_compressed(b.OUT / ("balance" + str(b.args.hz) + ".npz"), trace=raw)
    b.dump("balance" + str(b.args.hz), out)
    print(
        "Balance and inertial impulse",
        [(x["observed_Nm"], x["predicted_Nm"]) for x in out],
        flush=True,
    )


def whole(sim, b):
    from hand_greenhouse import add_greenhouse, CanopyInteraction
    from robot import spawn, Robot
    import resource, subprocess

    add_greenhouse(sim.stage)
    from fruit_interface import canopy

    canopy(sim.stage)
    # An unoccupied mounting site at the end of the aisle tests the complete
    # registry and solver footprint independently of contact-path selection.
    spawn(sim.stage, position=(0.0, -7.0, 1.245))
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    crop = CanopyInteraction(sim)
    records = json.loads((b.CROP / "build/canopy_organs.json").read_text())
    plants = {records[k]["plant"] for k in crop.fracture.keys}
    patches = sim.physics_sim_view.create_rigid_body_view(
        "/World/Crop/SoftFruit/*/Patch*"
    )
    times = []
    for i in range(52):
        start = time.perf_counter()
        crop.step()
        times.append(time.perf_counter() - start)
        if i % 13 == 0:
            print("Whole solver", i, flush=True)
    assert len(plants) == 132 and len(crop.fracture.keys) == 2992
    assert (
        torch.isfinite(robot.view.get_link_transforms()).all()
        and torch.isfinite(crop.fracture.fruit.get_transforms()).all()
    )
    programs = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    b.dump(
        "whole",
        dict(
            hz=b.args.hz,
            solver=os.environ.get("LINKBOT_SOLVER", "1"),
            asset_sha256=__import__("hashlib")
            .sha256(Path(b.ASSET).read_bytes())
            .hexdigest(),
            plants=len(plants),
            fruit=len(crop.fracture.keys),
            patches=patches.count,
            station_fruits=crop.station_history.cores.count,
            station_history_sectors=crop.station_history.patches.count,
            rigid_robot_links=len(robot.view.shared_metatype.link_names),
            commands=len(robot.active),
            steps=len(times),
            warmup=12,
            timed_steps_s=1 / np.mean(times[12:]),
            step_ms=[t * 1000 for t in times],
            peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            process_GPU_MiB=next(
                (
                    v.split(",")[-1].strip()
                    for v in programs.splitlines()
                    if v.split(",")[0].strip() == str(os.getpid())
                ),
                None,
            ),
            released=int((~crop.fracture.active).sum()),
        ),
    )
    crop.close()


def sweep(sim, b):
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools
    from robot import Robot, spawn

    spawn(sim.stage)
    sim.reset()
    bot = Robot(sim)
    v = bot.view
    names = bot.names
    events = {}

    def event(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            paths = [
                str(PhysicsSchemaTools.intToSdfPath(p)).rsplit("/", 1)[-1]
                for p in (h.actor0, h.actor1)
            ]
            depth = min(
                p.separation
                for p in data[
                    h.contact_data_offset : h.contact_data_offset + h.num_contact_data
                ]
            )
            key = " / ".join(sorted(paths))
            events[key] = min(events.get(key, 0.0), depth)

    _contact_subscription = (
        get_physx_simulation_interface().subscribe_contact_report_events(event)
    )
    home = np.array([b.J.get(n, {}).get("home_rad", 0.0) for n in names])
    tests = []

    def set_follow(q):
        for n, j in b.J.items():
            if m := j["mimic"]:
                q[names.index(n)] = float(m["multiplier"]) * q[
                    names.index(m["joint"])
                ] + float(m["offset"])
        return torch.tensor(q[None], dtype=torch.float32)

    for n in bot.active:
        for bound in ("lower_rad", "upper_rad"):
            q = home.copy()
            i = names.index(n)
            q[i] = b.J[n][bound]
            target = set_follow(q)
            v.set_dof_positions(target, b.IDX)
            v.set_dof_velocities(torch.zeros_like(target), b.IDX)
            v.set_dof_position_targets(target, b.IDX)
            events.clear()
            sim.step(render=False)
            tests.append(
                dict(
                    joint=n,
                    endpoint=bound,
                    requested=float(q[i]),
                    after_one_step=float(v.get_dof_positions()[0, i]),
                    pairs=dict(events),
                )
            )
    # Held-out, continuous, coordinated motion at 30 Hz target update.
    bot.reset()
    history = []
    q = home.copy()
    events.clear()
    for tick in range(round(1.6 * b.args.hz)):
        t = tick * b.DT
        if tick % max(1, b.args.hz // 30) == 0:
            w = math.sin(2 * math.pi * t / 1.6)
            q = home.copy()
            for side in ("left", "right"):
                for digit, sign in [("index", 1), ("middle", -1), ("thumb", 1)]:
                    for axis, amp in [(0, 0.10), (1, 0.23), (2, 0.18)]:
                        n = f"{side}_hand_{digit}_joint{axis}"
                        ii = names.index(n)
                        q[ii] = np.clip(
                            q[ii] + w * amp * sign,
                            b.J[n]["lower_rad"],
                            b.J[n]["upper_rad"],
                        )
            q[names.index("L6_Joint")] = 0.35 * w
            q[names.index("R6_Joint")] = -0.35 * w
            v.set_dof_position_targets(set_follow(q), b.IDX)
        sim.step(render=False)
        if tick % 8 == 0:
            history.append(b.values(v.get_dof_positions())[0])
    assert np.isfinite(history).all()
    np.savez_compressed(b.OUT / "self_motion.npz", q=history, names=names)
    b.dump(
        "self_motion",
        dict(
            hz=b.args.hz,
            endpoint_screens=tests,
            continuous_seconds=1.6,
            continuous_contacts=events,
        ),
    )
    print("Joint-end screens", len(tests), "continuous poses", len(history), flush=True)


def free(sim, b):
    from robot import Robot, spawn

    root = spawn(sim.stage)
    X.PhysxArticulationAPI(root).CreateEnabledSelfCollisionsAttr(False)
    base = sim.stage.GetPrimAtPath("/World/Robot/StaticPedestal/Surface")
    P.CollisionAPI(base).CreateCollisionEnabledAttr(False)
    if os.environ.get("LINKBOT_FREE_FIXTURE") == "1":
        b.isolate_no_contact(sim.stage)
    sim.reset()
    bot = Robot(sim)
    v = bot.view
    bot.reset()
    q = np.array([b.J.get(n, {}).get("home_rad", 0.0) for n in bot.names])

    def init(q):
        u = torch.tensor(q[None], dtype=torch.float32)
        v.set_dof_positions(u, b.IDX)
        v.set_dof_velocities(torch.zeros_like(u), b.IDX)
        v.set_dof_position_targets(u, b.IDX)

    res = b.impulse_checks(
        sim,
        v,
        v.shared_metatype,
        q,
        init,
        bot.names,
        list(v.shared_metatype.link_names),
    )
    b.dump("free" + str(b.args.hz), res)
    print(
        [(x["joint"], x["observed_accel"], x["predicted_accel"]) for x in res],
        flush=True,
    )


def posture(sim, b):
    from robot import Robot, spawn
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    spawn(sim.stage)
    sim.reset()
    bot = Robot(sim)
    v = bot.view
    counts = {}

    def hit(headers, data):
        for h in headers:
            if h.num_contact_data:
                key = " ".join(
                    sorted(
                        str(PhysicsSchemaTools.intToSdfPath(x)).rsplit("/", 1)[-1]
                        for x in (h.actor0, h.actor1)
                    )
                )
                c, dist = counts.get(key, (0, 0.0))
                counts[key] = (c + 1, min(dist, data[h.contact_data_offset].separation))

    _contact_subscription = (
        get_physx_simulation_interface().subscribe_contact_report_events(hit)
    )
    motion = json.loads((b.OUT / "motion.json").read_text())
    for t, q in motion["waypoints"][::2]:
        qs = q.copy()
        for n, j in b.J.items():
            if m := j["mimic"]:
                qs[n] = float(m["multiplier"]) * qs.get(
                    m["joint"], b.J[m["joint"]]["home_rad"]
                ) + float(m["offset"])
        cmd = torch.tensor(
            [[qs.get(n, b.J.get(n, {}).get("home_rad", 0.0)) for n in bot.names]],
            dtype=torch.float32,
        )
        v.set_dof_positions(cmd, b.IDX)
        v.set_dof_velocities(torch.zeros_like(cmd), b.IDX)
        v.set_dof_position_targets(cmd, b.IDX)
        counts.clear()
        tic = time.perf_counter()
        sim.step(render=False)
        print(
            "posture",
            t,
            round(time.perf_counter() - tic, 3),
            sorted(counts.items(), key=lambda a: -a[1][0])[:8],
            flush=True,
        )


def clearance(sim, b):
    from robot import Robot, spawn
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools

    spawn(sim.stage)
    sim.reset()
    bot = Robot(sim)
    v = bot.view
    source = json.loads((b.OUT / "motion.json").read_text())["waypoints"]
    events = {}

    def record(headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            a, c = sorted(
                str(PhysicsSchemaTools.intToSdfPath(x)).rsplit("/", 1)[-1]
                for x in (h.actor0, h.actor1)
            )
            if not (a.startswith("right_") or c.startswith("right_")):
                continue
            if not any(x in (a + c) for x in ("middle", "ring", "little")):
                continue
            vals = [
                d.separation
                for d in data[
                    h.contact_data_offset : h.contact_data_offset + h.num_contact_data
                ]
            ]
            events[a + " " + c] = min(events.get(a + " " + c, 0), min(vals))

    _contact_subscription = (
        get_physx_simulation_interface().subscribe_contact_report_events(record)
    )
    best = None
    rows = []
    for flex, mid, abduct in [
        (a, c, f)
        for a, c in [
            (0.12, 0.15),
            (0.35, 0.25),
            (0.65, 0.35),
            (1.20, 0.66),
            (1.4, 1.1),
            (0.10, 0.65),
            (0.55, 0.75),
        ]
        for f in [0.0, 0.10, -0.12]
    ]:
        values = {
            f"right_hand_{digit}_joint{i}": float(p)
            for digit in ["middle", "ring", "little"]
            for i, p in [(0, abduct), (1, flex), (2, mid)]
        }
        errors = []
        for idx in (0, 4, 5):
            qs = {**source[idx][1], **values}
            for n, j in b.J.items():
                if m := j["mimic"]:
                    qs[n] = float(m["multiplier"]) * qs.get(
                        m["joint"], b.J[m["joint"]]["home_rad"]
                    ) + float(m["offset"])
            cmd = torch.tensor(
                [[qs.get(n, b.J.get(n, {}).get("home_rad", 0.0)) for n in bot.names]],
                dtype=torch.float32,
            )
            v.set_dof_positions(cmd, b.IDX)
            v.set_dof_velocities(torch.zeros_like(cmd), b.IDX)
            v.set_dof_position_targets(cmd, b.IDX)
            events.clear()
            sim.step(render=False)
            errors.append(dict(events))
        depths = [-min(e.values(), default=0.0) for e in errors]
        score = (max(depths), sum(depths), sum(len(e) for e in errors))
        rows.append(dict(values=values, intersections=errors, score=score))
        if best is None or score < best["score"]:
            best = rows[-1]
        if score == (0.0, 0.0, 0):
            break
    b.dump("digit_clearance", dict(best=best, trials=rows))
    print("Unloaded hand clearance", best, flush=True)
