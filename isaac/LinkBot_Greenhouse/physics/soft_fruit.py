"""A deformable contact surface made of native PhysX spring-supported fruit sectors."""

from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics as P, UsdShade, Vt
from fruit_contact import CONFIG, STIFFNESS, individual, skin_material

HERE = Path(__file__).resolve().parent
CROP = json.loads((HERE / "canopy_parameters.json").read_text())
DIRECTIONS = np.array([v for v in product((-1, 0, 1), repeat=3) if any(v)], dtype=float)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)


def vec(a):
    return Gf.Vec3f(*map(float, a))


def quat(q):
    return Gf.Quatf(float(q[3]), vec(q[:3]))


def contact_mesh(stage, path, points):
    # Convex support samples preserve the patch limits and fit the GPU hull budget.
    n = np.arange(96) + 0.5
    z = 1 - 2 * n / 96
    basis = np.column_stack(
        (np.sqrt(1 - z * z) * np.cos(n * 2.399963), np.sqrt(1 - z * z) * np.sin(n * 2.399963), z)
    )
    cloud = points[np.unique((points @ np.vstack((basis, DIRECTIONS)).T).argmax(0))]
    h = ConvexHull(cloud)
    f = h.simplices.copy()
    flip = (
        np.cross(cloud[f[:, 1]] - cloud[f[:, 0]], cloud[f[:, 2]] - cloud[f[:, 0]]) * h.equations[:, :3]
    ).sum(1) < 0
    f[flip] = f[flip, ::-1]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(cloud.astype("f")))
    mesh.CreateFaceVertexCountsAttr([3] * len(f))
    mesh.CreateFaceVertexIndicesAttr(f.ravel().tolist())
    mesh.CreatePurposeAttr("guide")
    P.CollisionAPI.Apply(mesh.GetPrim())
    P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    prim = mesh.GetPrim()
    prim.AddAppliedSchema("PhysxCollisionAPI")
    for n, v in (("contactOffset", 0.0001), ("restOffset", 0.0)):
        prim.CreateAttribute("physxCollision:" + n, Sdf.ValueTypeNames.Float).Set(v)
    return mesh, h.area


def assembly(stage, root, core, origin, points, faces, maturity, excluded=(), fruit_id=None):
    """core and points use the same initial, world-aligned frame in metres."""
    root = str(root)
    corepath = core.GetPath()
    UsdGeom.Xform.Define(stage, root)
    original = P.MassAPI(core)
    mass = original.GetMassAttr().Get()
    center = np.array(original.GetCenterOfMassAttr().Get())
    if not np.isfinite(center).all():
        center = np.zeros(3)
    axes = original.GetPrincipalAxesAttr().Get()
    rot = (
        Rotation.from_quat([*axes.GetImaginary(), axes.GetReal()]).as_matrix()
        if axes and abs(axes.GetReal()) + axes.GetImaginary().GetLength() > 0
        else np.eye(3)
    )
    inertia = rot @ np.diag(original.GetDiagonalInertiaAttr().Get()) @ rot.T
    geo = (points[faces].min((0, 1)) + points[faces].max((0, 1))) / 2
    # Keep the PhysX actor present when the source fruit has no other enabled collider.
    kernel = UsdGeom.Sphere.Define(stage, str(corepath) + "/InnerKernel")
    kernel.CreateRadiusAttr(float(np.min(np.ptp(points[faces].reshape(-1, 3), axis=0)) * 0.1))
    kernel.AddTranslateOp().Set(Gf.Vec3d(*map(float, geo)))
    kernel.CreatePurposeAttr("guide")
    P.CollisionAPI.Apply(kernel.GetPrim())
    radial = points[faces].mean(1) - geo
    radial /= np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1.e-12)
    # Wider principal caps keep the calibrated platen footprint on one pair at 20 N.
    # Diagonal and corner caps retain collision coverage for other contact directions.
    ids = np.argmax(radial @ DIRECTIONS.T + .095*(np.count_nonzero(DIRECTIONS,axis=1)==1), axis=1)
    profile = individual(maturity, fruit_id)
    initial = profile.k_low
    low = CONFIG["reference_force_N"]
    high = CONFIG["high_load_N"]
    upper = profile.k_high
    tangent = (high-low)/(high/upper-low/initial)
    stiffness = 2000*tangent
    parallel_k = 2000*(initial-tangent)
    cap_force = low*(1-tangent/initial)
    patch_mass = mass * CONFIG["surface_mass_fraction"] / len(DIRECTIONS)
    locations = []
    paths = []
    cap_areas = []
    local_inertias = []
    mat = UsdShade.Material.Define(stage, root + "/Surface")
    material = skin_material(mat.GetPrim(),profile)
    material.CreateRestitutionAttr(0.0)
    for i, axis in enumerate(DIRECTIONS):
        shell = points[np.unique(faces[ids == i])]
        location = shell.mean(0)
        locations.append(location)
        # Each thin convex cap spans whole source triangles at its boundary.
        cloud = np.vstack((shell, geo + (shell - geo) * 0.85)) - location
        path = root + f"/Patch{i:02d}"
        paths.append(path)
        xf = UsdGeom.Xform.Define(stage, path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, origin + location)))
        prim = xf.GetPrim()
        P.RigidBodyAPI.Apply(prim)
        prim.AddAppliedSchema("PhysxRigidBodyAPI")
        prim.CreateAttribute("physxRigidBody:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(192)
        prim.CreateAttribute("physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(0)
        prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
        m = P.MassAPI.Apply(prim)
        m.CreateMassAttr(patch_mass)
        m.CreateCenterOfMassAttr(vec([0, 0, 0]))
        diag = patch_mass * (np.square(np.ptp(cloud, axis=0)).sum() - np.square(np.ptp(cloud, axis=0))) / 12
        m.CreateDiagonalInertiaAttr(vec(diag))
        local_inertias.append(np.diag(diag))
        cap, area = contact_mesh(stage, path + "/Contact", cloud)
        cap_areas.append(area)
        UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(mat, materialPurpose="physics")
        j = P.Joint.Define(stage, root + f"/Spring{i:02d}")
        j.CreateBody0Rel().SetTargets([corepath])
        j.CreateBody1Rel().SetTargets([path])
        j.CreateLocalPos0Attr(vec(location))
        j.CreateLocalPos1Attr(vec([0, 0, 0]))
        frame = Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*axis)).GetQuat()
        q = Gf.Quatf(float(frame.GetReal()), vec(frame.GetImaginary()))
        j.CreateLocalRot0Attr(q)
        j.CreateLocalRot1Attr(q)
        for a in (("rotX",) if fruit_id is not None else ("transY", "transZ", "rotX", "rotY", "rotZ")):
            limit = P.LimitAPI.Apply(j.GetPrim(), a)
            limit.CreateLowAttr(1)
            limit.CreateHighAttr(-1)
        travel = float(np.linalg.norm(location - geo) * CONFIG["radial_travel_fraction"])
        limit = P.LimitAPI.Apply(j.GetPrim(), "transX")
        limit.CreateLowAttr(-travel)
        limit.CreateHighAttr(travel)
        drive = P.DriveAPI.Apply(j.GetPrim(), "transX")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(stiffness)
        drive.CreateDampingAttr(float(2 * CONFIG["surface_damping_ratio"] * np.sqrt(stiffness * patch_mass)))
        j.CreateCollisionEnabledAttr(False)
        # Two parallel springs: the second saturates at the light-load knee.
        extra = P.Joint.Define(stage, root + f"/Capped{i:02d}")
        extra.CreateBody0Rel().SetTargets([corepath])
        extra.CreateBody1Rel().SetTargets([path])
        extra.CreateLocalPos0Attr(vec(location))
        extra.CreateLocalPos1Attr(vec([0,0,0]))
        extra.CreateLocalRot0Attr(q);extra.CreateLocalRot1Attr(q)
        aux = P.DriveAPI.Apply(extra.GetPrim(), "transX")
        aux.CreateTypeAttr("force");aux.CreateStiffnessAttr(parallel_k)
        aux.CreateMaxForceAttr(cap_force);aux.CreateDampingAttr(0.)
        extra.CreateCollisionEnabledAttr(False)
        if fruit_id is not None:
            # Native shear and tilt let an off-axis pad displace and flatten a sector at its edge.
            shear=CONFIG["shear_to_radial_tangent"]
            damping=drive.GetDampingAttr().Get()
            for axis_name in ("transY","transZ"):
                limit=P.LimitAPI.Apply(j.GetPrim(),axis_name)
                limit.CreateLowAttr(-travel);limit.CreateHighAttr(travel)
                tangential=P.DriveAPI.Apply(j.GetPrim(),axis_name)
                tangential.CreateTypeAttr("force")
                tangential.CreateStiffnessAttr(stiffness*shear)
                tangential.CreateDampingAttr(damping*np.sqrt(shear))
            lever=CONFIG["tilt_lever_fraction"]*float(np.linalg.norm(np.ptp(np.asarray(cap.GetPointsAttr().Get()),axis=0)))
            rotational=stiffness*lever**2
            for axis_name in ("rotY","rotZ"):
                limit=P.LimitAPI.Apply(j.GetPrim(),axis_name)
                limit.CreateLowAttr(-CONFIG["tilt_limit_deg"]);limit.CreateHighAttr(CONFIG["tilt_limit_deg"])
                tip=P.DriveAPI.Apply(j.GetPrim(),axis_name)
                tip.CreateTypeAttr("force")
                tip.CreateStiffnessAttr(float(np.deg2rad(rotational)))
                tip.CreateDampingAttr(float(np.deg2rad(2*CONFIG["surface_damping_ratio"]*np.sqrt(rotational*max(diag)))))
                capped_tilt=P.DriveAPI.Apply(extra.GetPrim(),axis_name)
                capped_tilt.CreateTypeAttr("force")
                capped_tilt.CreateStiffnessAttr(float(np.deg2rad(CONFIG["tilt_knee_multiplier"]*rotational)))
                capped_tilt.CreateMaxForceAttr(CONFIG["tilt_knee_lever_factor"]*low*lever)
        prim.AddAppliedSchema("PhysxContactReportAPI")
        prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.)
    if fruit_id is not None:
        # A broad platen engages multiple sectors. Distribute the high-load tissue support
        # by their measured convex surface areas while retaining a common small-load knee.
        weights=np.clip((np.array(cap_areas)/np.mean(cap_areas))**CONFIG["sector_area_exponent"],
                        *CONFIG["sector_area_weight_limits"])
        initial_patch=2000*initial
        small=CONFIG["small_strain_scale"]
        for i,weight in enumerate(weights):
            spring=stage.GetPrimAtPath(root+f"/Spring{i:02d}")
            extra=stage.GetPrimAtPath(root+f"/Capped{i:02d}")
            k=min(1.01*initial_patch,float(weight)*stiffness)
            normal=P.DriveAPI.Get(extra,"transX")
            normal.GetStiffnessAttr().Set(small*initial_patch-k)
            normal.GetMaxForceAttr().Set(low*(1-k/(small*initial_patch)))
            for name in ("transX","transY","transZ","rotY","rotZ"):
                drive=P.DriveAPI.Get(spring,name)
                drive.GetStiffnessAttr().Set(drive.GetStiffnessAttr().Get()*k/stiffness)
                drive.GetDampingAttr().Set(drive.GetDampingAttr().Get()*float(np.sqrt(k/stiffness)))
                if name.startswith("rot"):
                    tilt=P.DriveAPI.Get(extra,name)
                    tilt.GetStiffnessAttr().Set(small*tilt.GetStiffnessAttr().Get())
    locations = np.array(locations)
    carried = patch_mass * len(paths)
    core_mass = mass - carried
    core_center = (mass * center - patch_mass * locations.sum(0)) / core_mass

    def parallel(m, r):
        return m * (np.eye(3) * np.dot(r, r) - np.outer(r, r))

    core_inertia = inertia - parallel(core_mass, core_center - center)
    for r, I in zip(locations, local_inertias):
        core_inertia -= I + parallel(patch_mass, r - center)
    eig, R = np.linalg.eigh(core_inertia)
    if eig.min() <= 0:
        raise ValueError("Nonphysical core inertia for " + str(corepath))
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    original.GetMassAttr().Set(core_mass)
    original.CreateCenterOfMassAttr(vec(core_center))
    original.CreateDiagonalInertiaAttr(vec(eig))
    original.CreatePrincipalAxesAttr(quat(Rotation.from_matrix(R).as_quat()))
    for i, path in enumerate(paths):
        P.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path)).CreateFilteredPairsRel().SetTargets(
            list(dict.fromkeys([str(corepath), *excluded, *paths[i + 1 :]]))
        )
    return dict(
        path=root,
        rigid_path=str(corepath),
        flesh_mass=carried,
        maturity=maturity,
        locations=locations,
        geo=geo,
        paths=paths,
        origin=origin,
        total_mass=mass,
    )


def selected_fruits(fruit_ids, plants, all_fruit):
    if not plants and not all_fruit:
        return list(dict.fromkeys(fruit_ids))
    records = json.loads((HERE / "build/canopy_organs.json").read_text())
    crop = [r for r in records.values() if r["kind"] == "Fruit"]
    missing = set(plants) - {r["plant"] for r in crop}
    if missing:
        raise ValueError(f"Unknown plant IDs: {sorted(missing)}")
    selected = [r["id"] for r in crop if all_fruit or r["plant"] in plants]
    if all_fruit:
        selected.extend(json.loads((HERE / "build/sorting.json").read_text())["bodies"])
    return list(dict.fromkeys([*fruit_ids, *selected]))


def initial_exclusions(stage):
    from collections import defaultdict
    result=defaultdict(set)
    for prim in stage.Traverse():
        if prim.HasAPI(P.FilteredPairsAPI):
            path=str(prim.GetPath())
            for target in P.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets():
                result[path].add(str(target))
                result[str(target)].add(path)
    return result


def activate_fruits(stage, asset, fruit_ids, *, source_pairs=None, render_data=True):
    records = json.loads((HERE / "build/canopy_organs.json").read_text())
    station = json.loads((HERE / "build/sorting.json").read_text())
    lookup = {r["id"]: k for k, r in records.items() if r["kind"] == "Fruit"}
    unknown = set(fruit_ids) - set(lookup) - set(station["bodies"])
    if unknown:
        raise ValueError(f"Unknown fruit IDs: {sorted(unknown)}")
    paths = {
        fid: (
            asset + "/Context/SimFruit/" + lookup[fid]
            if fid in lookup
            else asset + "/Station/Fruit/" + fid.replace("-", "_")
        )
        for fid in dict.fromkeys(fruit_ids)
    }
    if source_pairs is None:
        source_pairs=initial_exclusions(stage)
    excluded={p:set(source_pairs.get(p,())) for p in paths.values()}
    active = {}
    cache = UsdGeom.XformCache()
    with np.load(HERE / "build/canopy_templates.npz") as canopy, np.load(HERE / "build/sorting.npz") as table:
        for fid, path in paths.items():
            prim = stage.GetPrimAtPath(path)
            key = prim.GetName()
            if fid in lookup:
                record = records[key]
                tpl = record["template"]
                faces = canopy[tpl + "t"]
                points = canopy[tpl + "p"] @ np.asarray(record["matrix"]).T
                original = next(
                    p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh) and p.GetName().startswith("Berry_")
                )
                colliders = [stage.GetPrimAtPath(path + "/Contacts/Skin")]
                maturity = record["maturity"]
                pedkey = "P_" + key[2:]
                excluded[path].update(
                    [
                        asset + "/Context/SimPedicel/" + pedkey,
                        asset + "/Context/SimTruss/" + records[pedkey]["parent"],
                    ]
                )
            else:
                part = next(i for i, p in enumerate(station["parts"]) if p["body"] == fid and p["pericarp"])
                tag = str(part)
                faces = table[tag + "t"][table[tag + "m"] == 0]
                points = table[tag + "p"]
                original = next(p for p in prim.GetChildren() if p.GetName().startswith("M" + tag + "_"))
                colliders = [p for p in prim.GetChildren() if p.GetName().startswith("SkinCollider")]
                maturity = station["bodies"][fid]["maturity"]
            for p in colliders:
                P.CollisionAPI(p).CreateCollisionEnabledAttr(False)
            origin = np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation())
            root = asset + "/SoftFruit/" + key
            data = assembly(stage, root, prim, origin, points, faces, maturity, sorted(excluded[path]),fruit_id=fid)
            if not render_data:
                active[key]=data
                continue
            # Store the actual rendered vertices (covers Blender's UV splits and scar).
            drawable = UsdGeom.Mesh(original)
            raw = np.asarray(drawable.GetPointsAttr().Get(), dtype=float)
            transform = np.asarray(cache.GetLocalToWorldTransform(original))
            local = raw @ transform[:3, :3] + transform[3, :3] - origin
            directions = local - data["geo"]
            directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
            score = directions @ DIRECTIONS.T
            weights = np.exp(34 * (score - score.max(axis=1, keepdims=True)))
            weights /= weights.sum(1, keepdims=True)
            data.update(
                drawable=drawable, raw=raw, local=local, weights=weights, inv_visual=np.linalg.inv(transform[:3, :3])
            )
            active[key] = data
    active_paths={v["rigid_path"]:v for v in active.values()}
    for a in active.values():
        for other in sorted(excluded[a["rigid_path"]] & active_paths.keys()):
            b=active_paths[other]
            for path in a["paths"]:
                rel = P.FilteredPairsAPI(stage.GetPrimAtPath(path)).GetFilteredPairsRel()
                for target in b["paths"]:
                    rel.AddTarget(target)
    return active


class FruitSurface:
    """Read actual patch poses, interpolate the source skin in its local material frame."""

    def __init__(self, simview, active):
        self.bodies = []
        for data in active.values():
            patches = simview.create_rigid_body_view(data["path"] + "/Patch*")
            core = simview.create_rigid_body_view(data["rigid_path"])
            if patches.count != 26 or core.count != 1:
                raise RuntimeError("Incomplete contact shell")
            order = [patches.prim_paths.index(p) for p in data["paths"]]
            self.bodies.append((data, core, patches, order))

    def _poses(self):
        for data, core, patches, order in self.bodies:
            pose = core.get_transforms()[0].cpu().numpy()
            patch_poses = patches.get_transforms()[order].cpu().numpy()
            inverse = Rotation.from_quat(pose[3:]).inv()
            local = inverse.apply(patch_poses[:,:3] - pose[:3])
            rotations = inverse * Rotation.from_quat(patch_poses[:,3:])
            yield data, local - data["locations"], rotations

    def offsets(self):
        for data, offset, _ in self._poses():
            yield data, offset

    def update(self):
        for data, offset, rotations in self._poses():
            delta = data["weights"] @ offset
            for i, rot in enumerate(rotations.as_matrix()-np.eye(3)):
                relative = data["local"] - data["locations"][i]
                delta += data["weights"][:,i,None] * (relative @ rot.T)
            vertices = data["raw"] + delta @ data["inv_visual"]
            data["drawable"].GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices.astype("f")))

    def restore(self):
        for data, _, _, _ in self.bodies:
            points = Vt.Vec3fArray.FromNumpy(data["raw"].astype("f"))
            data["drawable"].GetPointsAttr().Set(points)
