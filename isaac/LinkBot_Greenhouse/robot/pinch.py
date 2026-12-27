"""Opposing production finger pads on linear force stages, contacting real fruit-sector USDs."""

import json

import numpy as np
import torch
from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdPhysics as P, UsdShade, PhysxSchema as X
from scipy.spatial.transform import Rotation

from experiments import transform
from fruit_contact import finger_material


def quat(rotation):
    q = Rotation.from_matrix(rotation).as_quat()
    return Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3]))


def tissue(stage, root, record, key, folder, center, *, fixed_core=True):
    stem = root + "/Core"
    core = G.Xform.Define(stage, stem)
    if fixed_core:
        core.AddTranslateOp().Set(Gf.Vec3d(*center))
        P.RigidBodyAPI.Apply(core.GetPrim())
        P.MassAPI.Apply(core.GetPrim()).CreateMassAttr(1.0)
        fixed = X.PhysxRigidBodyAPI.Apply(core.GetPrim())
        fixed.CreateLockedPosAxisAttr(7)
        fixed.CreateLockedRotAxisAttr(7)
    else:
        core.GetPrim().GetReferences().AddReference(
            str(folder.parent / "greenhouse_hand.usda"),
            "/Greenhouse/Context/SimFruit/" + key,
        )
        core.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*center))
        # A single-fruit reference excludes neighbors and materials outside the source core.
        P.FilteredPairsAPI.Apply(core.GetPrim()).CreateFilteredPairsRel().SetTargets([])
        source_core = "/Greenhouse/Context/SimFruit/" + key
        source_path = str(folder.parent / "greenhouse_hand.usda")
        source = Usd.Stage.Open(source_path)
        for collider in Usd.PrimRange(source.GetPrimAtPath(source_core)):
            if not collider.HasAPI(P.CollisionAPI):
                continue
            material, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial(
                "physics"
            )
            if not material or not material.GetPrim().HasAPI(P.MaterialAPI):
                continue
            local_material = UsdShade.Material.Define(
                stage, root + "/CoreMaterials/" + material.GetPrim().GetName()
            )
            local_material.GetPrim().GetReferences().AddReference(
                source_path, material.GetPath()
            )
            local_collider = stage.GetPrimAtPath(
                str(collider.GetPath()).replace(source_core, stem, 1)
            )
            UsdShade.MaterialBindingAPI.Apply(local_collider).Bind(
                local_material, materialPurpose="physics"
            )
    tissue = G.Xform.Define(stage, root + "/Tissue")
    tissue.GetPrim().GetReferences().AddReference(
        str(folder / (record["plant"] + ".usdc")), "/Greenhouse/SoftFruit/" + key
    )
    from fruit_interface import author

    author(stage.GetPrimAtPath(root + "/Tissue/Surface"))
    first = root + "/Tissue/Patch00"
    orig = np.array(
        stage.GetPrimAtPath(first).GetAttribute("xformOp:translate").Get()
    ) - np.array(P.Joint.Get(stage, root + "/Tissue/Spring00").GetLocalPos0Attr().Get())
    tissue.AddTranslateOp().Set(Gf.Vec3d(*(center - orig)))
    cache = G.XformCache()
    cloud = []
    for i in range(26):
        p = root + f"/Tissue/Patch{i:02}"
        for prefix in ["Spring", "Capped"]:
            joint = P.Joint.Get(stage, root + f"/Tissue/{prefix}{i:02}")
            joint.CreateBody0Rel().SetTargets([stem])
            joint.CreateBody1Rel().SetTargets([p])
        P.FilteredPairsAPI.Apply(
            stage.GetPrimAtPath(p)
        ).CreateFilteredPairsRel().SetTargets(
            [stem] + [root + f"/Tissue/Patch{j:02}" for j in range(i + 1, 26)]
        )
        sh = G.Mesh.Get(stage, p + "/Contact")
        h = np.array(cache.GetLocalToWorldTransform(sh.GetPrim()))
        cloud.extend(np.array(sh.GetPointsAttr().Get()) @ h[:3, :3] + h[3, :3])
    return np.array(cloud)


def jaw(stage, asset, root, finger, cfg, points, inward, mat):
    path = root + ("/Left" if inward > 0 else "/Right")
    anchor = points[np.argmin(points[:, 0] * inward)]
    norm, w = (np.array(cfg[k]) for k in ("normal", "width"))
    local = np.column_stack((norm, w, np.cross(norm, w)))
    world = np.diag([inward, 1, inward])
    rot = world @ local.T
    original = asset.GetPrimAtPath("/Robot/" + finger + "_pad")
    shapes = [p for p in original.GetChildren() if p.HasAPI(P.CollisionAPI)]
    vertices = []
    for p in shapes:
        h = np.array(G.Xformable(p).GetLocalTransformation())
        vertices.extend(
            np.array(G.Mesh(p).GetPointsAttr().Get()) @ h[:3, :3] + h[3, :3]
        )
    cloud = np.array(vertices)
    heights = cloud @ norm
    apex = cloud[heights > heights.max() - 0.00015].mean(0)
    pos = anchor - rot @ apex - np.array([0.0007 * inward, 0, 0])
    art = G.Xform.Define(stage, path).GetPrim()
    P.ArticulationRootAPI.Apply(art)
    api = X.PhysxArticulationAPI.Apply(art)
    api.CreateSolverPositionIterationCountAttr(64)
    api.CreateSolverVelocityIterationCountAttr(4)
    for name, mass in [("Mount", 0.1), ("Carriage", 0.078), ("Pad", 0.002)]:
        obj = G.Xform.Define(stage, path + "/" + name).GetPrim()
        transform(obj, pos, rot)
        P.RigidBodyAPI.Apply(obj)
        ma = P.MassAPI.Apply(obj)
        ma.CreateMassAttr(mass)
        if name == "Pad":
            src = P.MassAPI(original)
            for a in ("CenterOfMass", "DiagonalInertia", "PrincipalAxes"):
                getattr(ma, "Create" + a + "Attr")(
                    getattr(src, "Get" + a + "Attr")().Get()
                )
            X.PhysxContactReportAPI.Apply(obj).CreateThresholdAttr(0.0)
            for p in shapes:
                dest = stage.OverridePrim(path + "/Pad/" + p.GetName())
                dest.GetReferences().AddReference(
                    asset.GetRootLayer().realPath, str(p.GetPath())
                )
                UsdShade.MaterialBindingAPI.Apply(dest).Bind(
                    mat, materialPurpose="physics"
                )
    fix = P.FixedJoint.Define(stage, path + "/Anchor")
    fix.CreateBody1Rel().SetTargets([path + "/Mount"])
    fix.CreateLocalRot0Attr(quat(rot))
    fix.CreateLocalPos0Attr(Gf.Vec3f(*pos))
    slide = P.PrismaticJoint.Define(stage, path + "/Rail")
    slide.CreateAxisAttr("X")
    slide.CreateLowerLimitAttr(-0.025)
    slide.CreateUpperLimitAttr(0.035)
    slide.CreateBody0Rel().SetTargets([path + "/Mount"])
    slide.CreateBody1Rel().SetTargets([path + "/Carriage"])
    slide.CreateLocalRot0Attr(quat(local))
    slide.CreateLocalRot1Attr(quat(local))
    pad = P.PrismaticJoint.Define(stage, path + "/Compliance")
    pad.GetPrim().GetReferences().AddReference(
        asset.GetRootLayer().realPath, "/Robot/Joints/" + finger + "_compliance"
    )
    pad.CreateBody0Rel().SetTargets([path + "/Carriage"])
    pad.CreateBody1Rel().SetTargets([path + "/Pad"])
    print(path, "intended contact", anchor, "root", pos, flush=True)
    return path


def run(sim, b):
    records = json.loads((b.CROP / "build/canopy_organs.json").read_text())
    asset = Usd.Stage.Open(b.ASSET)
    stage = sim.stage
    for p in stage.Traverse():
        if p.IsA(P.Scene):
            P.Scene(p).CreateGravityMagnitudeAttr(0.0)
    cover = b.CROP / "scenes/greenhouse_hand.usda"
    layer = Sdf.Layer.FindOrOpen(str(cover))
    folder = (cover.parent / layer.subLayerPaths[0]).parent
    mat = finger_material(stage, "/World/Material", "DragonSkin30")
    samples = [
        next(
            (k, v)
            for k, v in records.items()
            if v["kind"] == "Fruit"
            and (v["id"] == "R02-P03/T02.02" if m == "Red" else v["maturity"] == m)
        )
        for m in ("Mature green", "Pink", "Red")
    ]
    for i, (key, record) in enumerate(samples):
        root = f"/World/Bench/B{i}"
        cloud = tissue(stage, root, record, key, folder, np.array([0.0, i * 0.25, 0.2]))
        for inward, f in [
            (1, "right_hand_thumb_link4"),
            (-1, "right_hand_index_link3"),
        ]:
            jaw(stage, asset, root, f, b.D["pads"][f], cloud, inward, mat)
    sim.reset()
    sv = sim.physics_sim_view
    views = [
        sv.create_articulation_view("/World/Bench/B*/" + n) for n in ("Left", "Right")
    ]
    senses = [
        sv.create_rigid_contact_view("/World/Bench/B*/" + n + "/Pad")
        for n in ("Left", "Right")
    ]
    banks = [
        sv.create_rigid_body_view("/World/Bench/B*/" + k)
        for k in (
            "Tissue/Patch00",
            "Core",
            "Left/Mount",
            "Right/Mount",
            "Left/Pad",
            "Right/Pad",
        )
    ]
    for v in banks:
        print(
            "initial rig poses",
            v.prim_paths,
            b.values(v.get_transforms())[:, :3],
            flush=True,
        )
    from fruit_history import FruitHistory

    fixture_keys = {
        f"/World/Bench/B{i}/Core": key for i, (key, r) in enumerate(samples)
    }
    history = FruitHistory(
        sim, "/World/Bench", banks[1], records, fixture_keys=fixture_keys
    )
    traces = []
    N = len(samples)
    idx = torch.arange(N, dtype=torch.int32)
    for step in range(round(4.4 * b.args.hz)):
        t = step * b.DT
        force = np.interp(
            t,
            [0, 0.2, 0.6, 1.0, 1.4, 1.9, 2.4, 2.9, 3.4, 3.9, 4.1],
            [0, 0.2, 0.2, 2.45, 2.45, 10, 10, 20, 20, 0.2, 0],
        )
        for v in views:
            e = torch.zeros((N, 2))
            e[:, v.shared_metatype.dof_names.index("Rail")] = force
            v.set_dof_actuation_forces(e, idx)
        history.step(b.DT)
        sim.step(render=False)
        if step == b.args.hz // 2:
            for v in banks:
                print(
                    "loaded rig poses",
                    v.prim_paths,
                    b.values(v.get_transforms())[:, :3],
                    flush=True,
                )
        record = []
        for view, sense in zip(views, senses):
            order = np.argsort(view.prim_paths)
            so = np.argsort(sense.sensor_paths)
            q = b.values(view.get_dof_positions())[order]
            rr, pp = (
                view.shared_metatype.dof_names.index(k) for k in ("Rail", "Compliance")
            )
            record.append(
                np.column_stack(
                    (
                        q[:, rr],
                        q[:, pp],
                        abs(b.values(sense.get_net_contact_forces(b.DT))[so, 0]),
                    )
                )
            )
        traces.append(np.stack(record))
    a = np.array(traces)
    tag = "pinch" + str(b.args.hz)
    time = np.arange(len(a)) * b.DT

    def mean(t):
        return a[(time > t - 0.10) & (time < t)].mean(0)

    ref = mean(0.58)
    report = []
    for i, (key, rec) in enumerate(samples):
        table = []
        for force, t in [(0.2, 0.58), (2.45, 1.38), (10, 2.38), (20, 3.38), (0, 4.38)]:
            x = mean(t)[:, i]
            dist = (x - ref[:, i]) * 1000
            table.append(
                dict(
                    applied_N=force,
                    measured_N=x[:, 2].tolist(),
                    pad_compression_mm=(-1000 * x[:, 1]).tolist(),
                    carriage_closure_mm=float(dist[:, 0].sum()),
                    fruit_closure_rel_to_0p2N_mm=float(dist[:, :2].sum()),
                )
            )
        report.append(dict(fruit=rec["id"], maturity=rec["maturity"], plateaus=table))
    for case in report:
        loads = case["plateaus"][1:4]
        case["projected_normal_within_15pct"] = [
            bool(np.allclose(p["measured_N"], p["applied_N"], rtol=0.15)) for p in loads
        ]
        for plateau in loads:
            plateau["spring_force_N"] = (
                np.asarray(plateau["pad_compression_mm"]) * b.D["pad_spring_N_m"] / 1000
            ).tolist()
        case["spring_within_15pct"] = [
            bool(np.allclose(p["spring_force_N"], p["applied_N"], rtol=0.15))
            for p in loads
        ]
        assert all(np.isfinite(a).flat) and all(min(p["measured_N"]) > 0 for p in loads)
        assert all(
            y["fruit_closure_rel_to_0p2N_mm"] > x["fruit_closure_rel_to_0p2N_mm"]
            for x, y in zip(loads, loads[1:])
        ), case
    b.dump(tag, report)
    np.savez_compressed(b.OUT / (tag + ".npz"), time_s=time, rail_m_pad_m_force_N=a)
