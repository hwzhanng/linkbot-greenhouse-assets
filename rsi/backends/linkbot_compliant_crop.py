"""Experimental native compliant contacts for the picking workcell."""

from pathlib import Path


def compact_hull(stage, body):
    """Bake a GPU-sized hull in metres and preserve the six axial support points."""
    import numpy as np
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt
    from scipy.spatial import ConvexHull

    mesh = next(p for p in Usd.PrimRange(body) if p.IsA(UsdGeom.Mesh) and p.GetName().startswith("Berry_"))
    cache = UsdGeom.XformCache()
    transform = np.asarray(cache.GetLocalToWorldTransform(mesh) * cache.GetLocalToWorldTransform(body).GetInverse())
    vertices = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
    sources = vertices[ConvexHull(vertices).vertices]
    selected = list(dict.fromkeys([*sources.argmax(axis=0), *sources.argmin(axis=0)]))
    while len(selected) < min(32, len(sources)):
        planes = ConvexHull(sources[selected]).equations
        distance = (sources @ planes[:, :3].T + planes[:, 3]).max(axis=1)
        if distance.max() < 0.0001:
            break
        selected.append(int(distance.argmax()))
    cloud = sources[selected]
    hull = ConvexHull(cloud)
    faces = hull.simplices.copy()
    inward = (np.cross(cloud[faces[:, 1]] - cloud[faces[:, 0]], cloud[faces[:, 2]] - cloud[faces[:, 0]]) * hull.equations[:, :3]).sum(axis=1) < 0
    faces[inward] = faces[inward, ::-1]
    skin = UsdGeom.Mesh.Define(stage, body.GetPath().AppendChild("CompliantSkin"))
    skin.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(cloud.astype("f")))
    skin.CreateFaceVertexCountsAttr([3] * len(faces))
    skin.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
    skin.CreateSubdivisionSchemeAttr("none")
    skin.CreatePurposeAttr("guide")
    p = skin.GetPrim()
    UsdPhysics.CollisionAPI.Apply(p)
    UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
    phys = PhysxSchema.PhysxCollisionAPI.Apply(p)
    phys.CreateContactOffsetAttr(0.0001)
    phys.CreateRestOffsetAttr(0.)
    UsdPhysics.CollisionAPI(body.GetChild("Contacts").GetChild("Skin")).CreateCollisionEnabledAttr(False)
    return p


def bind_compliant_skin(skin, material, maturity, identifier):
    from pxr import PhysxSchema, UsdPhysics, UsdShade
    from fruit_contact import CONFIG, individual

    phys = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    profile = individual(maturity, identifier)
    # Two opposed contacts in series give this specimen's whole-fruit low-load stiffness.
    phys.CreateCompliantContactStiffnessAttr(2000.0 * profile.k_low)
    phys.CreateCompliantContactDampingAttr(CONFIG["contact_damping_Ns_m"])
    UsdPhysics.CollisionAPI(skin).CreateCollisionEnabledAttr(True)
    UsdShade.MaterialBindingAPI.Apply(skin).Bind(material, materialPurpose="physics")
    return profile


def use_compliant_skins(stage, plant):
    from pxr import Sdf, Usd, UsdPhysics, UsdShade
    from hand_greenhouse import HERE

    from backends.pick_basket import organ_records

    records = organ_records(Path(HERE).parent)
    keys = [k for k, row in records.items() if row["plant"] == plant and row["kind"] == "Fruit"]
    paths = [Sdf.Path("/Greenhouse/Context/SimFruit/" + k) for k in keys]
    bare = Usd.Stage.OpenMasked(str(HERE / "scenes/greenhouse.usda"), Usd.StagePopulationMask(paths))
    entries = []
    for key, path in zip(keys, paths):
        body = stage.GetPrimAtPath("/World/Crop/Context/SimFruit/" + key)
        src = UsdPhysics.MassAPI(bare.GetPrimAtPath(path))
        dst = UsdPhysics.MassAPI(body)
        for attr in ("Mass", "CenterOfMass", "DiagonalInertia", "PrincipalAxes"):
            getter = "Get" + attr + "Attr"
            getattr(dst, getter)().Set(getattr(src, getter)().Get())
        body.GetChild("InnerKernel").SetActive(False)
        root = stage.GetPrimAtPath("/World/Crop/SoftFruit/" + key)
        for p in root.GetChildren():
            if p.GetName() != "Surface":
                p.SetActive(False)
        material = UsdShade.Material(root.GetChild("Surface"))
        skin = compact_hull(stage, body)
        profile = bind_compliant_skin(skin, material, records[key]["maturity"], records[key]["id"])
        entries.append((body, material.GetPrim(), profile))
    return entries


class LoadDependentSkin:
    """Adjust each native contact stiffness to the specimen's bilateral secant curve."""

    def __init__(self, entries):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema
        self.entries = {}
        for core, material, profile in entries:
            stiffness = PhysxSchema.PhysxMaterialAPI(material).GetCompliantContactStiffnessAttr()
            self.entries[PhysicsSchemaTools.sdfPathToInt(core.GetPath())] = (stiffness, profile)
        self.impulses = {}
        self.previous = {}
        self.subscription = get_physx_simulation_interface().subscribe_full_contact_report_events(self.contact)

    def close(self):
        self.subscription = None
        for stiffness, profile in self.entries.values():
            stiffness.Set(2000. * profile.k_low)
        self.impulses.clear()
        self.previous.clear()

    def contact(self, headers, points, anchors):
        for header in headers:
            for actor, sign in ((header.actor0, 1), (header.actor1, -1)):
                if actor in self.entries:
                    group = self.impulses.setdefault(actor, [])
                    for hit in points[header.contact_data_offset:header.contact_data_offset + header.num_contact_data]:
                        group.append([sign * float(v) for v in hit.impulse])

    def advance(self, dt):
        import numpy as np
        from fruit_contact import CONFIG
        low, high = CONFIG["reference_force_N"], CONFIG["high_load_N"]
        # Signed opposite normals must not cancel bilateral squeeze. A one-sided
        # load also compresses the fruit against the pedicel or its own inertia.
        for actor in self.impulses.keys() | self.previous.keys():
            stiffness, profile = self.entries[actor]
            points = np.asarray(self.impulses.get(actor, ()))
            force = 0.
            if len(points):
                largest = points[np.linalg.norm(points, axis=1).argmax()]
                projected = points @ largest / max(1.e-12, np.linalg.norm(largest))
                force = max(projected.clip(0).sum(), -projected.clip(max=0).sum()) / dt
            if force <= low:
                secant = profile.k_low
            else:
                load = min(force, high)
                displacement = low / profile.k_low + (load-low)/(high-low) * (high/profile.k_high - low/profile.k_low)
                secant = load / displacement
            target = 2000. * secant
            previous = self.previous.get(actor, 2000. * profile.k_low)
            if abs(target-previous) > 0.005 * previous or (force <= low and previous != target):
                stiffness.Set(float(target))
                self.previous[actor] = target
            if force <= low:
                self.previous.pop(actor, None)
        self.impulses.clear()
