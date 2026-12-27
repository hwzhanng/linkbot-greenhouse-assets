"""Synchronous local RGB-D benchmark worker for Isaac Sim 6, paired with Isaac Lab 2.3."""

from multiprocessing.connection import Connection
from pathlib import Path
import os
import socket
import subprocess
import sys

SIZE = (640, 512)
HERE = Path(__file__).resolve().parent


class RgbdWorker:
    def __init__(self, paths, mesh_path, origin, log_path, launch_env):
        parent, child = socket.socketpair()
        self.connection = Connection(parent.detach())
        with child, open(log_path, "w") as log:
            self.process = subprocess.Popen(
                [
                    str(HERE / ".tools/isaac-view/bin/python"),
                    "-u",
                    __file__,
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
                env=launch_env,
                stdout=log,
                stderr=log,
            )
        self.connection.send((paths, mesh_path, origin.tolist()))
        if not self.connection.poll(300) or self.connection.recv() != "ready":
            self.process.terminate()
            raise RuntimeError(f"RGB-D worker startup failed, see {log_path}")

    def observe(self, poses, vertices):
        import numpy as np

        self.connection.send_bytes(poses.astype("f", copy=False).tobytes())
        self.connection.send_bytes(vertices.astype("f", copy=False).tobytes())
        if not self.connection.poll(90):
            raise TimeoutError("Timed out waiting for live RGB-D")
        rgb = np.frombuffer(self.connection.recv_bytes(), dtype="u1").reshape(
            SIZE[1], SIZE[0], 3
        )
        z = np.frombuffer(self.connection.recv_bytes(), dtype="f").reshape(
            SIZE[1], SIZE[0]
        )
        return rgb, z

    def close(self):
        self.connection.send_bytes(b"")
        self.connection.close()
        self.process.wait(timeout=60)
        if self.process.returncode:
            raise RuntimeError("RGB-D renderer exited with an error")


def render(fd):
    import numpy as np
    from isaacsim import SimulationApp

    app = SimulationApp(
        dict(
            headless=True,
            renderer="RayTracedLighting",
            multi_gpu=False,
            width=SIZE[0],
            height=SIZE[1],
        )
    )
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdLux, Vt

    connection = Connection(fd)
    paths, mesh_path, origin = connection.recv()
    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World/Crop").GetPrim().GetReferences().AddReference(
        str(HERE / "scenes/greenhouse.usda")
    )
    cache = UsdGeom.XformCache()
    ops = []
    for path in paths:
        if path.startswith("/World/Bench/Pad"):
            obj = UsdGeom.Sphere.Define(stage, path)
            obj.CreateRadiusAttr(0.008)
            obj.CreateDisplayColorAttr([Gf.Vec3f(0.07, 0.18, 0.22)])
            prim = obj.GetPrim()
        else:
            prim = stage.GetPrimAtPath(path)
        ops.append(
            (
                UsdGeom.Xformable(prim).MakeMatrixXform(),
                cache.GetParentToWorldTransform(prim).GetInverse(),
            )
        )
    mesh = UsdGeom.Mesh.Get(stage, mesh_path)
    assert mesh
    UsdLux.DomeLight.Define(stage, "/World/Bench/Light").CreateIntensityAttr(1800.0)
    cam = UsdGeom.Camera.Define(stage, "/World/Bench/Camera")
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(28.8)
    cam.CreateFocalLengthAttr(30.0)
    cam.CreateClippingRangeAttr((0.018, 30.0))
    cam.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(
            Gf.Vec3d(*(np.array(origin) + [-0.58, 0.09, 0.08])),
            Gf.Vec3d(*origin),
            Gf.Vec3d(0, 0, 1),
        )
        .GetInverse()
    )
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(str(cam.GetPath()), SIZE)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    for sensor in (rgb, depth):
        sensor.attach([product])
    for _ in range(35):
        app.update()
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
    connection.send("ready")
    while True:
        message = connection.recv_bytes()
        if not message:
            break
        poses = np.frombuffer(message, dtype="f").reshape(len(ops), 7)
        vertices = np.frombuffer(connection.recv_bytes(), dtype="f").reshape(-1, 3)
        for (op, parent_inv), p in zip(ops, poses):
            world = Gf.Matrix4d(1.0).SetRotate(
                Gf.Quatd(float(p[6]), Gf.Vec3d(*map(float, p[3:6])))
            )
            op.Set(world.SetTranslateOnly(Gf.Vec3d(*map(float, p[:3]))) * parent_inv)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices.copy()))
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        connection.send_bytes(np.asarray(rgb.get_data())[:, :, :3].tobytes())
        connection.send_bytes(np.asarray(depth.get_data(), dtype="f").tobytes())
    connection.close()
    for sensor in (rgb, depth):
        sensor.detach([product])
    product.destroy()
    app.close()


if __name__ == "__main__":
    try:
        fd = int(sys.argv.pop(1))
        render(fd)
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
