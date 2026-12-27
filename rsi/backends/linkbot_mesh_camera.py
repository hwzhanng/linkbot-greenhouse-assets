"""Local RGB-D from native PhysX poses and USD visual meshes, via CPU rasterization.

The sensor covers the active plant, central vine and robot shells. Uses diffuse
material albedos and a depth buffer, without RTX, shadows or transmitted light.
"""

import math

import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation


@njit(cache=True)
def _draw(vertices, faces, color, rgb, depth, focal):
    height, width = depth.shape
    for face in faces:
        a, b, c = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        # These local meshes lie well inside the near plane in the survey ROI.
        if min(a[2], b[2], c[2]) <= 0.018 or min(a[2], b[2], c[2]) > 1.5:
            continue
        ax, ay = a[0] * focal / a[2] + width / 2, a[1] * focal / a[2] + height / 2
        bx, by = b[0] * focal / b[2] + width / 2, b[1] * focal / b[2] + height / 2
        cx, cy = c[0] * focal / c[2] + width / 2, c[1] * focal / c[2] + height / 2
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-8:
            continue
        xmin, xmax = (
            max(0, math.floor(min(ax, bx, cx))),
            min(width - 1, math.ceil(max(ax, bx, cx))),
        )
        ymin, ymax = (
            max(0, math.floor(min(ay, by, cy))),
            min(height - 1, math.ceil(max(ay, by, cy))),
        )
        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                u = ((by - cy) * (x + 0.5 - cx) + (cx - bx) * (y + 0.5 - cy)) / den
                v = ((cy - ay) * (x + 0.5 - cx) + (ax - cx) * (y + 0.5 - cy)) / den
                w = 1.0 - u - v
                if min(u, v, w) < 0:
                    continue
                z = 1.0 / (u / a[2] + v / b[2] + w / c[2])
                if z < depth[y, x]:
                    depth[y, x] = z
                    rgb[y, x] = color


def _triangles(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    if (counts == 3).all():
        return indices.reshape(-1, 3)
    # Fan triangulate the convex polygons in the release meshes.
    starts = np.cumsum(counts) - counts
    fans = []
    for i in range(1, int(counts.max()) - 1):
        at = starts[counts > i + 1]
        fans.append(
            np.column_stack((indices[at], indices[at + i], indices[at + i + 1]))
        )
    return np.concatenate(fans)


def _albedo(mesh, palette):
    from pxr import UsdShade
    from PIL import Image

    material = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
    if not material:
        value = mesh.GetDisplayColorAttr().Get()
        linear = np.asarray(value[0]) if value else np.full(3, 0.3)
    else:
        key = str(material.GetPath())
        if key in palette:
            return palette[key]
        shader, _, _ = material.ComputeSurfaceSource()
        linear = None
        if shader:
            diffuse = shader.GetInput("diffuseColor")
            if diffuse:
                linear = diffuse.Get()
                connected = diffuse.GetConnectedSource()
                if connected:
                    texture = connected[0].GetPrim().GetAttribute("inputs:file").Get()
                    if texture and texture.resolvedPath:
                        with Image.open(texture.resolvedPath) as im:
                            sample = (
                                np.asarray(im.convert("RGB").resize((1, 1)))[0, 0] / 255
                            )
                        linear = sample**2.2
        if linear is None:
            linear = np.full(3, 0.3)
    srgb = (255 * np.clip(np.asarray(linear), 0, 1) ** (1 / 2.2)).astype(np.uint8)
    if material:
        palette[key] = srgb
    return srgb


class MeshCamera:
    def __init__(self, scene, offset, site, plant="R02-P03", station=None):
        from pxr import Usd, UsdGeom

        self.offset, self.site = offset, site
        self.station = station
        self.robot = scene.workcell.robot
        sim = scene.workcell.sim
        self.groups = []
        palette = {}
        cache = UsdGeom.XformCache()

        def load(path, moving):
            prim = sim.stage.GetPrimAtPath(path)
            if not prim:
                return []
            base = np.asarray(cache.GetLocalToWorldTransform(prim))
            inv = np.linalg.inv(base) if moving else np.eye(4)
            meshes = []
            it = iter(Usd.PrimRange(prim))
            for p in it:
                if (
                    p.GetName() in ("Contacts", "Colliders")
                    or p.GetName() == "InnerKernel"
                ):
                    it.PruneChildren()
                    continue
                if not p.IsA(UsdGeom.Mesh):
                    continue
                m = UsdGeom.Mesh(p)
                if (
                    m.ComputePurpose() not in ("default", "render")
                    or m.ComputeVisibility() == "invisible"
                ):
                    continue
                transform = np.asarray(cache.GetLocalToWorldTransform(p)) @ inv
                points = (
                    np.asarray(m.GetPointsAttr().Get()) @ transform[:3, :3]
                    + transform[3, :3]
                )
                meshes.append((points, _triangles(m), _albedo(m, palette)))
            return meshes

        sorting = (station or {}).get("kind") == "sorting"
        groups = ["/World/Table/Fruit"] if sorting else [
            "/World/Crop/Context/Sim" + kind for kind in ("Fruit", "Truss", "Pedicel", "Branch", "Leaf")
        ]
        for root in groups:
            view = sim.physics_sim_view.create_rigid_body_view(root + "/*")
            self.groups.append(
                (view.get_transforms, [load(p, True) for p in view.prim_paths])
            )
        robot_paths = [
            "/World/Robot/" + name
            for name in self.robot.view.shared_metatype.link_names
        ]
        self.groups.append(
            (
                lambda: self.robot.view.get_link_transforms()[0],
                [load(p, True) for p in robot_paths],
            )
        )
        if sorting:
            self.fixed = load("/World/Table/Fixture", False)
            return
        ctx = sim.stage.GetPrimAtPath("/World/Crop/Context")
        self.fixed = [
            mesh
            for p in ctx.GetChildren()
            if plant.replace("-", "_") in p.GetName()
            for mesh in load(str(p.GetPath()), False)
        ]

        if station is not None:
            # Also rasterize the physical basket and nearby fixed greenhouse structures.
            bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
            for p in ctx.GetChildren():
                if plant.replace("-", "_") in p.GetName() or not p.IsA(
                    UsdGeom.Boundable
                ):
                    continue
                box = bbox.ComputeWorldBound(p).ComputeAlignedRange()
                lo, hi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
                if np.all(lo < np.asarray(site) + [1.1, 0.9, 0.7]) and np.all(
                    hi > np.asarray(site) - [1.1, 0.9, 0.7]
                ):
                    self.fixed.extend(load(str(p.GetPath()), False))
            self.fixed.extend(load("/World/HandContact/PickBasket", False))

    def pose(self, shift):
        from pxr import Gf

        eye = np.asarray(self.site) + [-0.63, -0.11 + self.offset + shift, 0.025]
        if self.station is not None:
            eye = np.asarray(self.station["eye"]) + [0.0, self.offset + shift, 0.0]
        target = self.station.get("front_look_at", self.site) if self.station else self.site
        return (
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )

    def capture(self, shift):
        from crop_vision import detect

        mat = np.asarray(self.pose(shift))
        view = mat[:3, :3].T * np.array([1.0, -1.0, -1.0])
        rgb = np.zeros((512, 640, 3), dtype=np.uint8)
        depth = np.full((512, 640), np.inf, dtype=np.float32)
        focal = 30 * 640 / 36

        def render(meshes, rotation, origin):
            local_view = rotation @ view
            translation = (origin - mat[3, :3]) @ view
            for points, faces, color in meshes:
                vertices = points @ local_view + translation
                _draw(vertices, faces, color, rgb, depth, focal)

        render(self.fixed, np.eye(3), np.zeros(3))
        for read_poses, bodies in self.groups:
            poses = read_poses().cpu().numpy()
            rotations = Rotation.from_quat(poses[:, 3:]).as_matrix().transpose(0, 2, 1)
            for pose, rotation, meshes in zip(poses, rotations, bodies, strict=True):
                render(meshes, rotation, pose[:3])
        self.depth_frame = depth, mat, focal
        return rgb, detect(rgb, depth, mat, focal, self.site)

    def close(self):
        self.groups.clear()
        self.fixed.clear()
