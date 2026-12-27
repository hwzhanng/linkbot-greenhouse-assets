"""Build a fixed-base articulation from visual CAD, kinematics and explicit SI priors."""

from pathlib import Path
import json
import re
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom as G, UsdPhysics as P, UsdShade, Gf, Sdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build_surfaces import mesh_at, usdmesh, UP, MODEL, digest

CROP = Path(os.environ.get("LINKBOT_CROP", "/home/descfly/linkagent/physics"))
sys.path.insert(0, str(CROP))
from fruit_contact import finger_material
from pad_mesh import envelope, add_hull
from contact_mesh import author
from scipy.spatial import ConvexHull

INV = json.loads((HERE.parent / "rebuilt/inventory.json").read_text())
ROWS = {x["name"]: x for x in INV["links"]}
J = INV["source_joint_map"]
BY_CHILD = {x["child"]: x for x in J.values()}
POSE = {k: np.array(v["pose"]) for k, v in ROWS.items()}
SRC = ET.parse(MODEL)
PRIOR = next(UP.rglob("linkbot_physical_prior_v1.json"))
PRIORS = json.loads(PRIOR.read_text())
T = Sdf.ValueTypeNames
I = np.eye(4)
ROOT = "/Robot"


def owner(n):
    if n.endswith("hand_base_link"):
        return n
    j = BY_CHILD.get(n)
    return owner(j["parent"]) if j and j["type"] == "fixed" else n


def vec(v):
    return Gf.Vec3f(*map(float, v))


def quat(rot):
    q = Rotation.from_matrix(rot).as_quat()
    return Gf.Quatf(float(q[3]), vec(q[:3]))


def attr(p, n, t, value):
    p.CreateAttribute(n, t, custom=False).Set(value)


def xf(s, path, h):
    x = G.Xform.Define(s, path)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, h[:3, 3])))
    x.AddOrientOp().Set(quat(h[:3, :3]))
    return x.GetPrim()


def part_mass(n):
    e = SRC.find(f"link[@name='{n}']/inertial")
    old = float(e.find("mass").get("value"))
    mass = old
    rc = np.fromstring(e.find("origin").get("xyz"), sep=" ")
    rr = Rotation.from_euler(
        "xyz", np.fromstring(e.find("origin").get("rpy"), sep=" ")
    ).as_matrix()
    a = e.find("inertia").attrib
    inert = np.array(
        [[float(a["i" + "".join(sorted([i, j]))]) for j in "xyz"] for i in "xyz"]
    )
    if ROWS[n]["marker"]:
        mass = 0.0
    elif "_hand_" in n:
        # Redistribute the artificial terminal marker budget within the same finger.
        group = n.rsplit("_link", 1)[0]
        if n.endswith("base_link"):
            mass = 1.2 * 0.55
        else:
            members = [
                k
                for k, r in ROWS.items()
                if k.rsplit("_link", 1)[0] == group and not r["marker"]
            ]
            total = sum(
                float(SRC.find(f"link[@name='{k}']/inertial/mass").get("value"))
                for k in members
            )
            mass = 1.2 * (0.13 if "thumb" in n else 0.08) * old / total
    return old, mass, rc, rr @ inert @ rr.T * (mass / old)


def aggregate(parts):
    m = sum(x[0] for x in parts)
    c = sum(x[0] * x[1] for x in parts) / m
    inertia = sum(
        t + v * (np.eye(3) * ((a - c) @ (a - c)) - np.outer(a - c, a - c))
        for v, a, t in parts
    )
    return m, c, inertia


def body(s, n, h, props):
    p = xf(s, ROOT + "/" + n, h)
    P.RigidBodyAPI.Apply(p)
    p.AddAppliedSchema("PhysxRigidBodyAPI")
    attr(p, "physxRigidBody:maxDepenetrationVelocity", T.Float, 0.25)
    mass, c, inert = props
    ev, evec = np.linalg.eigh(inert)
    assert ev.min() > 0 and ev[-1] <= ev[:2].sum() + 1e-9, (n, ev)
    evec[:, 2] = np.cross(evec[:, 0], evec[:, 1])
    api = P.MassAPI.Apply(p)
    api.CreateMassAttr(float(mass))
    api.CreateCenterOfMassAttr(vec(c))
    api.CreateDiagonalInertiaAttr(vec(ev))
    api.CreatePrincipalAxesAttr(quat(evec))
    p.AddAppliedSchema("PhysxContactReportAPI")
    attr(p, "physxContactReport:threshold", T.Float, 0.0)
    return p


def set_frames(j, a, b, h0, h1):
    if a:
        j.CreateBody0Rel().SetTargets([ROOT + "/" + a])
    j.CreateBody1Rel().SetTargets([ROOT + "/" + b])
    j.CreateLocalPos0Attr(vec(h0[:3, 3]))
    j.CreateLocalRot0Attr(quat(h0[:3, :3]))
    j.CreateLocalPos1Attr(vec(h1[:3, 3]))
    j.CreateLocalRot1Attr(quat(h1[:3, :3]))
    j.CreateCollisionEnabledAttr(False)


def basis(axis):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    b = np.eye(3)[np.argmin(abs(a))]
    b -= a * (b @ a)
    b /= np.linalg.norm(b)
    h = np.eye(4)
    h[:3, :3] = np.column_stack((a, b, np.cross(a, b)))
    return h


def material(s, n, mu):
    m = UsdShade.Material.Define(s, ROOT + "/Materials/" + n)
    api = P.MaterialAPI.Apply(m.GetPrim())
    api.CreateStaticFrictionAttr(mu[0])
    api.CreateDynamicFrictionAttr(mu[1])
    api.CreateRestitutionAttr(0.0)
    return m


def collider(p, mat):
    P.CollisionAPI.Apply(p)
    p.AddAppliedSchema("PhysxCollisionAPI")
    attr(p, "physxCollision:contactOffset", T.Float, 0.00016)
    attr(p, "physxCollision:restOffset", T.Float, 0.0)
    UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, materialPurpose="physics")


def tip_basis(n):
    j = BY_CHILD[n]
    axis = np.fromstring(j["axis"], sep=" ")
    tip = next(v for v in J.values() if v["parent"] == n and v["type"] == "fixed")
    length = np.fromstring(tip["origin"]["xyz"], sep=" ")
    length -= axis * (axis @ length)
    length /= np.linalg.norm(length)
    # Surface toward flexion, along instantaneous velocity of the distal landmark.
    normal = np.cross(axis, length)
    normal /= np.linalg.norm(normal)
    return axis, length, normal


def distal(s, n, m, hard, pad, ledger):
    axis, long, normal = tip_basis(n)
    mid, uid = envelope(s, ROOT, n, m, axis, long, normal, hard, pad, usdmesh, collider)
    ledger[n] = dict(
        normal=normal.tolist(),
        length=long.tolist(),
        width=axis.tolist(),
        split_m=mid,
        cells=uid,
    )


def main():
    s = Usd.Stage.CreateNew(str(HERE / "robot.usdc"))
    root = G.Xform.Define(s, ROOT).GetPrim()
    s.SetDefaultPrim(root)
    G.SetStageUpAxis(s, "Z")
    G.SetStageMetersPerUnit(s, 1.0)
    P.SetStageKilogramsPerUnit(s, 1.0)
    P.ArticulationRootAPI.Apply(root)
    root.AddAppliedSchema("PhysxArticulationAPI")
    for key, t, v in [
        ("enabledSelfCollisions", T.Bool, True),
        ("solverPositionIterationCount", T.Int, 64),
        ("solverVelocityIterationCount", T.Int, 4),
        ("sleepThreshold", T.Float, 0.0),
    ]:
        attr(root, "physxArticulation:" + key, t, v)
    hard = material(s, "Housing", (0.45, 0.32))
    pad = finger_material(s, ROOT + "/Materials/DragonSkin30")
    base = xf(s, ROOT + "/StaticPedestal", I)
    base.GetReferences().AddReference(
        "../rebuilt/convex_geometry.usdc", "/Robot/base_link"
    )
    collider(s.OverridePrim(ROOT + "/StaticPedestal/Surface"), hard)
    frames = {}
    parts = {}
    spec = {}
    distals = {}
    massbook = {}
    names = {}
    padmass = 0.002
    calibration = next(
        UP.rglob("left_g20_motion_calibration_20260726.yaml")
    ).read_text()
    speeds = {
        k: float(v)
        for k, v in re.findall(
            r"joint: (\w+).*?velocity_limit_rad_s: ([\d.]+)", calibration
        )
    }
    for n in ROWS:
        o = owner(n)
        rel = np.linalg.inv(POSE[o]) @ POSE[n]
        frames[n] = rel
        old, m, c, t = part_mass(n)
        massbook[n] = dict(
            old_kg=old, mass_kg=m, owner=o, com_m=c.tolist(), tensor=t.tolist()
        )
        if not m:
            continue
        if "_hand_" in n and any(
            v["parent"] == n and ROWS[v["child"]]["marker"] for v in J.values()
        ):
            # Two equivalent nominal mass fractions with common CoM conserve the full CAD tensor.
            parts[n + "_pad"] = [(padmass, c, t * (padmass / m))]
            t = t * (1 - padmass / m)
            m -= padmass
            distals[n] = None
        parts.setdefault(o, []).append(
            (m, rel[:3, :3] @ c + rel[:3, 3], rel[:3, :3] @ t @ rel[:3, :3].T)
        )
    for n, pp in parts.items():
        props = aggregate(pp)
        body(s, n, POSE[n.removesuffix("_pad")], props)
        names[n] = dict(
            mass=float(props[0]), com=props[1].tolist(), inertia=props[2].tolist()
        )
    mating = P.FilteredPairsAPI.Apply(
        s.GetPrimAtPath(ROOT + "/StaticPedestal/Surface")
    ).CreateFilteredPairsRel()
    for side in ("L", "R"):
        mating.AddTarget(ROOT + "/" + side + "1_Link")
    fixed = P.FixedJoint.Define(s, ROOT + "/Joints/Mount")
    set_frames(fixed, None, "base_link", I, I)
    repairs = json.loads((HERE / "housing_repairs.json").read_text())["hulls"]
    for palm, flange in [
        ("left_hand_base_link", "L7_Link"),
        ("right_hand_base_link", "R7_Link"),
    ]:
        mount = P.FixedJoint.Define(s, ROOT + "/Joints/" + palm + "_load_cell")
        set_frames(mount, flange, palm, np.linalg.inv(POSE[flange]) @ POSE[palm], I)
    for n, r in ROWS.items():
        o = owner(n)
        linkpath = ROOT + "/" + o
        if n != o:
            linkpath += "/" + n
            xf(s, linkpath, frames[n])
        if r["marker"]:
            continue
        s.OverridePrim(linkpath + "/Shell").GetReferences().AddReference(
            "../rebuilt/shells.usdc", "/Robot/" + n + "/Shell"
        )
        if n == "base_link":
            continue
        if n in distals:
            mesh = mesh_at(UP / r["file"])
            distal(s, n, mesh, hard, pad, distals)
            j = P.PrismaticJoint.Define(s, ROOT + "/Joints/" + n + "_compliance")
            h = basis(distals[n]["normal"])
            set_frames(j, n, n + "_pad", h, h)
            j.CreateAxisAttr("X")
            j.CreateLowerLimitAttr(-0.0025)
            j.CreateUpperLimitAttr(0.0)
            drive = P.DriveAPI.Apply(j.GetPrim(), "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(12000.0)
            drive.CreateDampingAttr(4.0)
            drive.CreateMaxForceAttr(1000.0)
            # Shell and pad both adjoin the proximal finger segment.
            P.FilteredPairsAPI.Apply(
                s.GetPrimAtPath(ROOT + "/" + n + "_pad")
            ).CreateFilteredPairsRel().AddTarget(
                ROOT + "/" + owner(BY_CHILD[n]["parent"])
            )
        else:
            # Re-cook the CAD partitions in normalized local coordinates. The old
            # metre-scale hull cook uses an excessive tolerance on millimetre features.
            data = np.load(HERE.parent / ".work" / (r["cache_key"] + ".npz"))
            selected = repairs.get(n, [])
            if selected:
                mesh = mesh_at(UP / r["file"])
                centers = mesh.triangles_center
                distance = []
                for i in range(r["hulls"]):
                    planes = ConvexHull(data[f"v{i}"]).equations
                    distance.append(
                        np.max(centers @ planes[:, :3].T + planes[:, 3], axis=1)
                    )
                cells = np.argmin(distance, axis=0)
            for i in range(r["hulls"]):
                if i in selected:
                    ids = np.flatnonzero(cells == i)
                    if len(ids):
                        part = mesh.submesh([ids], append=True)
                        author(
                            s,
                            f"{linkpath}/Colliders/Seat{i:03d}",
                            part,
                            hard,
                            0.0025,
                            usdmesh,
                            collider,
                            depth=0.00004,
                        )
                    continue
                add_hull(
                    s,
                    f"{linkpath}/Colliders/Hull{i:03d}",
                    data[f"v{i}"].astype(float),
                    usdmesh,
                    hard,
                    collider,
                )
    for e in SRC.findall("joint"):
        k = e.get("name")
        v = J[k]
        if v["type"] == "fixed":
            continue
        p, c = v["parent"], v["child"]
        a = owner(p)
        h = basis(np.fromstring(v["axis"], sep=" "))
        joint = P.RevoluteJoint.Define(s, ROOT + "/Joints/" + k)
        pr = joint.GetPrim()
        set_frames(joint, a, c, np.linalg.inv(POSE[a]) @ POSE[c] @ h, h)
        joint.CreateAxisAttr("X")
        lim = e.find("limit")
        lo, hi = map(float, (lim.get("lower"), lim.get("upper")))
        d = PRIORS["joints"][k].copy()
        d.update(
            source_lower_rad=lo,
            source_upper_rad=hi,
            source_effort_nm=float(lim.get("effort")),
            parent=a,
            child=c,
            axis_child=v["axis"],
        )
        mm = v.get("mimic")
        speed = d["velocity_limit_rad_s"]
        if "_hand_" in k:
            alias = k.replace("right_", "left_")
            if mm:
                speed = speeds[mm["joint"].replace("right_", "left_")] * float(
                    mm["multiplier"]
                )
            else:
                speed = speeds[alias]
        for g in J.values():
            f = g["mimic"]
            if f and f["joint"] == k:
                lim2 = SRC.find(
                    f"joint[@name='{next(t for t, item in J.items() if item is g)}']/limit"
                )
                mul, off = float(f["multiplier"]), float(f["offset"])
                lo = max(lo, (float(lim2.get("lower")) - off) / mul)
                hi = min(hi, (float(lim2.get("upper")) - off) / mul)
        d.update(
            lower_rad=lo,
            upper_rad=hi,
            velocity_limit_rad_s=speed,
            mimic=mm,
            home_rad=float(np.clip(0.0, lo, hi)),
        )
        spec[k] = d
        joint.CreateLowerLimitAttr(float(np.degrees(lo)))
        joint.CreateUpperLimitAttr(float(np.degrees(hi)))
        pr.AddAppliedSchema("PhysxJointAPI")
        attr(pr, "physxJoint:maxJointVelocity", T.Float, float(np.degrees(speed)))
        attr(pr, "physxJoint:armature", T.Float, d["armature_kg_m2"])
        attr(
            pr,
            "physxJoint:jointFriction",
            T.Float,
            d["physx_joint_friction_coefficient"],
        )
        if mm:
            prefix = "physxMimicJoint:rotX:"
            pr.AddAppliedSchema("PhysxMimicJointAPI:rotX")
            for key, t, val in [
                ("gearing", T.Float, -float(mm["multiplier"])),
                ("offset", T.Float, float(np.degrees(-float(mm["offset"])))),
                ("referenceJointAxis", T.Token, "rotX"),
            ]:
                attr(pr, prefix + key, t, val)
            pr.CreateRelationship(prefix + "referenceJoint", custom=False).SetTargets(
                [ROOT + "/Joints/" + mm["joint"]]
            )
        else:
            drive = P.DriveAPI.Apply(pr, "angular")
            drive.CreateTypeAttr("force")
            for setter, val in [
                (drive.CreateMaxForceAttr, d["effort_limit_nm"]),
                (drive.CreateStiffnessAttr, np.radians(d["stiffness_nm_rad"])),
                (drive.CreateDampingAttr, np.radians(d["drive_damping_nm_s_rad"])),
                (drive.CreateTargetPositionAttr, np.degrees(d["home_rad"])),
            ]:
                setter(float(val))
        pr.AddAppliedSchema("PhysicsJointStateAPI:angular")
        attr(
            pr,
            "state:angular:physics:position",
            T.Float,
            float(np.degrees(d["home_rad"])),
        )
    # Leaf pad shares the distal joint trajectory, carries no independent command.
    # Persist a feasible assembly pose, including gear offsets, in the joint-state API.
    bind = json.loads((HERE / "neutral.json").read_text())
    for k, d in spec.items():
        q = bind.get(k, d["home_rad"])
        d["home_rad"] = q
        pr = s.GetPrimAtPath(ROOT + "/Joints/" + k)
        pr.GetAttribute("state:angular:physics:position").Set(float(np.degrees(q)))
        if not d["mimic"]:
            P.DriveAPI(pr, "angular").CreateTargetPositionAttr(float(np.degrees(q)))
    s.GetRootLayer().Save()
    (HERE / "parameters.json").write_text(
        json.dumps(
            dict(
                source=INV["commit"],
                urdf_sha256=digest(MODEL),
                prior_sha256=digest(PRIOR),
                joints=spec,
                physical_parts=massbook,
                rigid_bodies=names,
                pads=distals,
                pad_spring_N_m=12000,
                pad_damper_Ns_m=4,
                pad_travel_m=0.0025,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        "Built",
        len(names),
        "rigid links,",
        len(spec),
        "revolutes,",
        len(distals),
        "elastic pads",
        flush=True,
    )


if __name__ == "__main__":
    main()
    from transmission import write

    write()
    import crown

    crown.build()

    import housing

    housing.build()

    import exterior, blend_skin, product

    exterior.build()
    blend_skin.build()
    product.build()

    import finite_tip, fruit_release, ledger, provenance

    finite_tip.build()
    fruit_release.build()
    ledger.export()
    provenance.run()
