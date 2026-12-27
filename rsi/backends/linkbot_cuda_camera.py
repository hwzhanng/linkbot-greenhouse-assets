"""Ray-cast the survey camera against live USD triangles on the PhysX GPU."""
import numpy as np
import torch
import warp as wp

from backends.linkbot_mesh_camera import MeshCamera


@wp.kernel
def _world_vertices(local: wp.array(dtype=wp.vec3), owner: wp.array(dtype=int),
                    poses: wp.array(dtype=wp.transform), world: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    world[i] = wp.transform_point(poses[owner[i]], local[i])


@wp.kernel
def _raycast(mesh: wp.uint64, colors: wp.array(dtype=wp.vec3), eye: wp.vec3,
             right: wp.vec3, up: wp.vec3, forward: wp.vec3, focal: float,
             shaded: int, rgb: wp.array2d(dtype=wp.vec3), z: wp.array2d(dtype=float)):
    y, x = wp.tid()
    direction = wp.normalize(forward + right * ((float(x) + 0.5 - 320.0) / focal)
                             - up * ((float(y) + 0.5 - 256.0) / focal))
    cosine = wp.dot(direction, forward)
    near = 0.018 / cosine
    hit = wp.mesh_query_ray(mesh, eye + direction * near, direction, 1.5 / cosine - near)
    if hit.result:
        z[y, x] = (hit.t + near) * cosine
        brightness = float(1.0)
        if shaded:
            brightness = 0.45 + 0.55 * wp.abs(wp.dot(hit.normal, wp.vec3(0.30, -0.40, 0.8660254)))
        rgb[y, x] = colors[hit.face] * brightness
    else:
        z[y, x] = 1.0e10
        rgb[y, x] = wp.vec3(0.0)


class CudaCamera(MeshCamera):
    def __init__(self, scene, offset, site, plant, station):
        super().__init__(scene, offset, site, plant, station)
        self.shaded_sensor = getattr(scene, "vendor_timing", False)
        self.device = getattr(self, 'render_device', scene.workcell.sim.cfg.device)
        points, triangles, owners, colors = [], [], [], []
        vertex_count = 0
        bodies = [self.fixed] + [meshes for _, group in self.groups for meshes in group]
        for body, meshes in enumerate(bodies):
            for verts, faces, color in meshes:
                if not len(faces):
                    continue
                points.append(verts)
                owners.append(np.full(len(verts), body, np.int32))
                triangles.append(faces + vertex_count)
                colors.append(np.broadcast_to(color, (len(faces), 3)))
                vertex_count += len(verts)
        self.local = wp.array(np.concatenate(points), dtype=wp.vec3, device=self.device)
        self.owner = wp.array(np.concatenate(owners), dtype=int, device=self.device)
        self.world = wp.empty_like(self.local)
        self.faces = wp.array(np.concatenate(triangles).reshape(-1), dtype=int, device=self.device)
        self.colors = wp.array(np.concatenate(colors), dtype=wp.vec3, device=self.device)
        self.rgb = wp.empty((512, 640), dtype=wp.vec3, device=self.device)
        self.z = wp.empty((512, 640), dtype=float, device=self.device)
        self.mesh = None

    def render(self, shift, *, view=None):
        from pxr import Gf
        identity = torch.tensor([[0, 0, 0, 0, 0, 0, 1]], dtype=torch.float32, device=self.device)
        poses = torch.cat([identity] + [reader().to(self.device) for reader, _ in self.groups]).contiguous()
        stream = wp.stream_from_torch(torch.cuda.current_stream(poses.device))
        with wp.ScopedStream(stream):
            wp.launch(_world_vertices, len(self.local), inputs=[self.local, self.owner,
                      wp.from_torch(poses, dtype=wp.transform), self.world], device=self.device)
            if self.mesh is None:
                self.mesh = wp.Mesh(self.world, self.faces)
            else:
                self.mesh.refit()
            mat = np.asarray(self.pose(shift) if view is None else Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(*view[0]), Gf.Vec3d(*view[1]), Gf.Vec3d(0, 0, 1)
            ).GetInverse())
            focal = 30 * 640 / 36
            wp.launch(_raycast, (512, 640), inputs=[self.mesh.id, self.colors,
                      wp.vec3(*mat[3, :3]), wp.vec3(*mat[0, :3]), wp.vec3(*mat[1, :3]),
                      wp.vec3(*-mat[2, :3]), focal, int(self.shaded_sensor or view is not None),
                      self.rgb, self.z], device=self.device)
            rgb = self.rgb.numpy().astype(np.uint8)
            depth = self.z.numpy()
        depth[depth > 1.5] = np.inf
        if view is None:
            self.depth_frame = depth, mat, focal
        return rgb

    def capture(self, shift):
        from crop_vision import detect

        rgb = self.render(shift)
        return rgb, detect(rgb, *self.depth_frame, self.site)
