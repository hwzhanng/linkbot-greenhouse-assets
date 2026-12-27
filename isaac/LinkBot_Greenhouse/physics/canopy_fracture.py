"""Evaluate local bending rupture from the simulated material frames of each fruit and truss."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import UsdPhysics
from stem_response import MODEL


def rotate(q, v):
    cross = 2 * torch.linalg.cross(q[:, :3], v)
    return v + q[:, 3:] * cross + torch.linalg.cross(q[:, :3], cross)


class CanopyFracture:
    def __init__(self, stage, context, fruit, truss, records, values, compute_device=None):
        self.stage, self.context, self.fruit, self.truss = stage, context, fruit, truss
        self.keys = [p.rsplit("/", 1)[-1] for p in fruit.prim_paths]
        tk = {p.rsplit("/", 1)[-1]: i for i, p in enumerate(truss.prim_paths)}
        self.view_device = fruit.get_transforms().device
        device = compute_device or self.view_device
        ped = ["P_" + k[2:] for k in self.keys]
        self.truss_ids = torch.tensor(
            [tk[records[k]["parent"]] for k in ped], device=device
        )
        self.index = {"AZ_" + k[2:]: i for i, k in enumerate(self.keys)}
        self.active = torch.ones(len(ped), device=device, dtype=torch.bool)

        def tensor(a):
            return torch.as_tensor(np.asarray(a), device=device, dtype=torch.float32)

        tangents = np.asarray(
            [np.subtract(o[1], o[0]) for o in [records[k]["line"] for k in ped]]
        )
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        self.tangent = tensor(tangents)
        # The USD drive targets express the truss relative to the fruit.
        rest = Rotation.from_rotvec(
            -np.deg2rad([values[k]["dead_load_target_deg"] for k in ped])
        )
        self.rest = tensor(rest.apply(tangents))
        self.k = tensor([values[k]["stiffness_Nm_rad"] for k in ped])
        self.threshold = tensor([values[k]["break_torque_Nm"] for k in ped])
        # Read the actual D6 spring. A compliant or rescaled joint must report its own force.
        self.axial_k = tensor(
            [
                UsdPhysics.DriveAPI(
                    stage.GetPrimAtPath(context + "/Joints/AZ_" + k[2:]), "transX"
                )
                .GetStiffnessAttr()
                .Get()
                for k in ped
            ]
        )
        self.fruit_anchor = tensor(
            [
                np.subtract(records[k]["az"], records[f]["center"])
                for k, f in zip(ped, self.keys)
            ]
        )
        self.truss_anchor = tensor(
            [
                np.subtract(records[k]["az"], records[records[k]["parent"]]["center"])
                for k in ped
            ]
        )
        self.factor = tensor(
            [
                MODEL["maturity_factor"][records[f]["maturity"]]
                * values[k]["break_force_N"]
                / 47.085
                for k, f in zip(ped, self.keys)
            ]
        )
        maturity = [records[f]["maturity"] for f in self.keys]
        self.torque_limit = tensor(
            [
                MODEL["torsion_limit_Nm"][stage]
                * (values[k]["break_force_N"] / 47.085) ** 1.5
                for k, stage in zip(ped, maturity)
            ]
        )
        self.kt = self.torque_limit / tensor(
            np.deg2rad([MODEL["torsion_reference_deg"][s] for s in maturity])
        )
        self.rows = torch.arange(len(ped), dtype=torch.int32, device=self.view_device)
        self.angles = tensor(MODEL["twist_degree"])
        self.forces = tensor(MODEL["tensile_N"])
        self.prev = torch.zeros_like(self.k)
        self.twist = torch.zeros_like(self.k)
        self.failure = {}
        self.last_tension = torch.zeros_like(self.k)

    def native_break(self, name):
        idx = self.index.get(name)
        if idx is not None:
            self.active[idx] = False
            self.twist[idx] = 0
            self.last_tension[idx] = 0

    def update(self, support=None, dt=None):
        fp = self.fruit.get_transforms().to(self.active.device)
        tp = self.truss.get_transforms().to(self.active.device)[self.truss_ids]
        fq = fp[:, 3:]
        tq = tp[:, 3:]
        # Conjugate(truss) * fruit, resolved about the unloaded material tangent.
        a = -tq[:, :3]
        b = fq[:, :3]
        imag = tq[:, 3:] * b + fq[:, 3:] * a + torch.linalg.cross(a, b)
        real = tq[:, 3] * fq[:, 3] - (a * b).sum(1)
        wrapped = 2 * torch.atan2((imag * self.tangent).sum(1), real)
        self.twist += ((wrapped - self.prev + torch.pi) % (2 * torch.pi) - torch.pi) * self.active
        self.prev = wrapped
        degrees = torch.rad2deg(self.twist.abs()).clamp(max=360.0)
        j = torch.searchsorted(self.angles, degrees).clamp(1, len(self.angles) - 1)
        u = (degrees - self.angles[j - 1]) / (self.angles[j] - self.angles[j - 1])
        limit = self.factor * torch.lerp(self.forces[j - 1], self.forces[j], u)
        delta = (
            fp[:, :3]
            + rotate(fq, self.fruit_anchor)
            - tp[:, :3]
            - rotate(tq, self.truss_anchor)
        )
        self.last_tension = (delta * rotate(tq, self.tangent)).sum(1).clamp(
            min=0
        ) * self.axial_k * self.active
        tension_fail = self.last_tension >= limit
        shaft = rotate(fq, self.tangent)
        neutral = rotate(tq, self.rest)
        angle = torch.atan2(
            torch.linalg.vector_norm(torch.linalg.cross(shaft, neutral), dim=1),
            (shaft * neutral).sum(1),
        )
        moment = self.k * angle
        torsion = self.kt * self.twist
        twist_fail = torsion.abs() >= self.torque_limit
        released = (
            torch.nonzero(
                self.active & ((moment >= self.threshold) | twist_fail | tension_fail)
            )
            .flatten()
            .cpu()
            .tolist()
        )
        changes = []
        for i in released:
            name = "AZ_" + self.keys[i][2:]
            joint = UsdPhysics.Joint.Get(self.stage, self.context + "/Joints/" + name)
            joint.GetJointEnabledAttr().Set(False)
            self.failure[name] = {
                "mechanism": "twist_pull"
                if bool(tension_fail[i])
                else "torsion"
                if bool(twist_fail[i])
                else "bending",
                "torsion_Nm": float(torsion[i]),
                "relative_twist_deg": float(torch.rad2deg(self.twist[i].abs())),
                "tension_N": float(self.last_tension[i]),
                "limit_N": float(limit[i]),
            }
            self.native_break(name)
            changes.append((name, float(moment[i]), float(angle[i])))
        reaction = rotate(tq, self.tangent) * (torsion * self.active)[:, None]
        self.fruit.apply_forces_and_torques_at_position(
            None, (-reaction).contiguous().to(self.view_device), None, self.rows, True
        )
        if support is not None:
            impulse = (dt * reaction).cpu().numpy()
            if not hasattr(self, "truss_cpu"):
                self.truss_cpu = self.truss_ids.cpu().numpy()
            np.add.at(support.impulse, self.truss_cpu, impulse[:, 2])
            np.add.at(support.tilt_impulse, self.truss_cpu, impulse[:, :2])
        return changes


class TrussFlexure:
    """Three supported rotation coordinates per truss, driven by world-space contact impulses.

    Fruit, distal stalks and tools remain native PhysX actors. The generalized
    inertia includes the currently attached fruit about their own truss base.
    """

    def __init__(self, stage, context, views, organs, values, cfg, device, soft=None):
        from pxr import PhysicsSchemaTools, Sdf
        from omni.physx import get_physx_simulation_interface

        self.view = views["Truss"]
        names = [p.rsplit("/", 1)[-1] for p in self.view.prim_paths]
        indices = {k: i for i, k in enumerate(names)}
        self.base = np.array([organs[k]["center"] for k in names])
        self.stiffness = np.array([values[k]["stiffness_Nm_rad"] for k in names])
        self.inertia = np.array(
            [
                values[k]["yaw_inertia_at_com_kg_m2"]
                + values[k]["mass_kg"]
                * np.sum(np.asarray(values[k]["com_local_m"])[:2] ** 2)
                for k in names
            ]
        )
        self.limit = np.deg2rad(cfg["truss_lateral_limit_deg"])
        self.ratio = cfg["damping_ratio"]["Truss"]
        self.yaw = np.zeros(len(names))
        self.velocity = np.zeros_like(self.yaw)
        self.impulse = np.zeros_like(self.yaw)
        self.external = np.zeros_like(self.yaw)
        self.actors = {}
        self.detach = {}
        self.fruit_truss = {}
        self.tilt = np.zeros((len(names), 2))
        self.tilt_speed = np.zeros_like(self.tilt)
        self.tilt_external = np.zeros_like(self.tilt)
        self.tilt_impulse = np.zeros_like(self.tilt)
        self.unload_moment = np.zeros_like(self.tilt)
        self.tilt_inertia = np.column_stack([self.inertia, self.inertia])
        self.dead_load = {}
        self.tilt_limit = np.deg2rad(12.0)
        self.max_tilt = 0.0
        for kind in ("Fruit", "Pedicel", "Truss"):
            for path in views[kind].prim_paths:
                k = path.rsplit("/", 1)[-1]
                actor = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
                if kind == "Truss":
                    self.actors[actor] = indices[k]
                    continue
                stem = "P_" + k[2:]
                i = indices[organs[stem]["parent"]]
                self.actors[actor] = i
                arm = (
                    np.array(organs[k]["center"])
                    + values[k]["com_local_m"]
                    - self.base[i]
                )
                inertia = (
                    values[k]["mass_kg"] * (arm[:2] @ arm[:2])
                    + values[k]["yaw_inertia_at_com_kg_m2"]
                )
                self.inertia[i] += inertia
                m = values[k]["mass_kg"]
                di = (
                    m * np.array([arm[1] ** 2 + arm[2] ** 2, arm[0] ** 2 + arm[2] ** 2])
                    + values[k]["yaw_inertia_at_com_kg_m2"]
                )
                self.tilt_inertia[i] += di
                weight = np.array([-arm[1], arm[0]]) * m * 9.81
                self.dead_load.setdefault("AZ_" + k[2:], []).append((i, di, weight))
                self.detach.setdefault("AZ_" + k[2:], []).append((actor, i, inertia))
                if kind == "Fruit":
                    self.fruit_truss[k] = i
        self.surface_actors = {}
        self.surface_moment_impulse = {}
        for key, data in (soft or {}).items():
            if key not in self.fruit_truss:
                continue
            owner = self.fruit_truss[key]
            for path in data["paths"]:
                actor = PhysicsSchemaTools.sdfPathToInt(Sdf.Path(path))
                self.actors[actor] = owner
                self.surface_actors[actor] = key
                self.detach["AZ_" + key[2:]].append((actor, owner, 0.0))
        self.device = device
        self.cpu = str(device).startswith("cpu")
        self.surface_friction_moment = {}
        self.subscription = (
            get_physx_simulation_interface().subscribe_full_contact_report_events(
                self.contact
            )
        )

    def close(self):
        self.subscription = None

    def contact(self, headers, data, anchors):
        for h in headers:
            a, b = self.actors.get(h.actor0), self.actors.get(h.actor1)
            if a == b:
                continue
            normal = data[
                h.contact_data_offset : h.contact_data_offset + h.num_contact_data
            ]
            shear = anchors[
                h.friction_anchors_offset : h.friction_anchors_offset
                + h.num_friction_anchors_data
            ]
            for actor, owner, sign in ((h.actor0, a, 1), (h.actor1, b, -1)):
                if owner is None:
                    continue
                bx, by, bz = self.base[owner]
                fruit = self.surface_actors.get(actor)
                for points, friction in ((normal, False), (shear, True)):
                    for hit in points:
                        x, y, z = hit.position
                        x, y, z = x - bx, y - by, z - bz
                        fx, fy, fz = hit.impulse
                        mx, my, mz = (
                            sign * (y * fz - z * fy),
                            sign * (z * fx - x * fz),
                            sign * (x * fy - y * fx),
                        )
                        self.impulse[owner] += mz
                        self.tilt_impulse[owner, 0] += mx
                        self.tilt_impulse[owner, 1] += my
                        if fruit is not None:
                            self.surface_moment_impulse[fruit] = (
                                self.surface_moment_impulse.get(fruit, 0.0) + abs(mz)
                            )
                            if friction:
                                self.surface_friction_moment[fruit] = (
                                    self.surface_friction_moment.get(fruit, 0.0)
                                    + np.sqrt(mx * mx + my * my + mz * mz)
                                )

    def release(self, name):
        for i, di, weight in self.dead_load.pop(name, ()):
            self.tilt_inertia[i] -= di
            self.unload_moment[i] -= weight
        for actor, i, inertia in self.detach.pop(name, ()):
            self.actors.pop(actor, None)
            self.inertia[i] -= inertia
        self.fruit_truss.pop("F_" + name[3:], None)

    def fruit_load(self, key, world_position, force_xy, torque_z=0.0):
        i = self.fruit_truss.get(key)
        if i is not None:
            arm = world_position[:2] - self.base[i, :2]
            height = world_position[2] - self.base[i, 2]
            self.tilt_external[i] += height * np.array([-force_xy[1], force_xy[0]])
            self.external[i] += arm[0] * force_xy[1] - arm[1] * force_xy[0] + torque_z

    def integrate(self, dt):
        # Implicit Euler for I*qdd + c*qd + k*q = tau. The vertical gravitational
        # load has no moment around this axis. Contact data is already an impulse.
        damping = 2 * self.ratio * np.sqrt(self.stiffness * self.inertia)
        velocity = (
            self.inertia * self.velocity
            + self.impulse
            + dt * (self.external - self.stiffness * self.yaw)
        ) / (self.inertia + dt * damping + dt**2 * self.stiffness)
        self.impulse.fill(0)
        self.external.fill(0)
        new = np.clip(self.yaw + dt * velocity, -self.limit, self.limit)
        self.velocity = np.where(np.abs(new) >= self.limit, 0.0, velocity)
        # The source pose is already loaded. Contact torque and removal of attached weight
        # drive two root bending coordinates about the horizontal axes.
        kt = 4 * self.stiffness[:, None]
        it = np.maximum(self.tilt_inertia, 1.0e-7)
        ct = 2 * 0.8 * np.sqrt(it * kt)
        rate = (
            it * self.tilt_speed
            + self.tilt_impulse
            + dt * (self.unload_moment + self.tilt_external - kt * self.tilt)
        ) / (it + dt * ct + dt**2 * kt)
        self.tilt_impulse.fill(0)
        self.tilt_external.fill(0)
        tilt = np.clip(self.tilt + dt * rate, -self.tilt_limit, self.tilt_limit)
        self.tilt_speed = np.where(abs(tilt) >= self.tilt_limit, 0.0, rate)
        ids = np.flatnonzero(
            (np.abs(new - self.yaw) > 1e-9)
            | np.any(abs(tilt - self.tilt) > 1e-8, axis=1)
        )
        self.tilt = tilt
        self.max_tilt = max(self.max_tilt, float(abs(tilt).max()))
        self.yaw = new
        if not len(ids):
            return
        pose = np.zeros((len(self.yaw), 7), dtype=np.float32)
        pose[:, :3] = self.base
        pose[:, 3:] = Rotation.from_euler(
            "xyz", np.column_stack((self.tilt, new))
        ).as_quat()
        batch = torch.as_tensor(pose, device=self.device)
        select = torch.as_tensor(ids, dtype=torch.int32, device=self.device)
        if self.cpu:
            self.view.set_kinematic_targets(batch, select)
        else:
            self.view.set_transforms(batch, select)


class GpuCropContacts:
    """Read GPU PhysX contact tensors and project normal impulses onto truss yaw.

    Net impulses use each organ's center of mass. Registered tool/target pairs
    replace that lever arm with the actual contact point for each manifold entry.
    """

    def __init__(
        self, simview, context, views, flexure, organs, values, tools, soft=None
    ):
        self.flexure = flexure
        self.net = {}
        truss_index = {
            p.split("/")[-1]: i for i, p in enumerate(views["Truss"].prim_paths)
        }
        self.truss_index = truss_index
        self.views = views
        self.pairs = {}
        self.surfaces = []
        for key, data in (soft or {}).items():
            if key not in flexure.fruit_truss:
                continue
            pattern = data["path"] + "/Patch*"
            sensor = simview.create_rigid_contact_view(pattern)
            rigid = simview.create_rigid_body_view(pattern)
            order = [rigid.prim_paths.index(p) for p in sensor.sensor_paths]
            self.surfaces.append((key, sensor, rigid, order))
        self.locations = {}
        for kind in ("Truss", "Fruit", "Pedicel"):
            rigid = views[kind]
            ids = {p.rsplit("/", 1)[-1]: i for i, p in enumerate(rigid.prim_paths)}
            sensor = simview.create_rigid_contact_view(context + "/Sim" + kind + "/*")
            names = [p.rsplit("/", 1)[-1] for p in sensor.sensor_paths]
            assert set(names) == set(ids)
            device = rigid.get_transforms().device
            remap = torch.tensor([ids[k] for k in names], device=device)
            com = torch.tensor([values[k]["com_local_m"] for k in names], device=device)
            truss = np.array(
                [
                    truss_index[
                        k if kind == "Truss" else organs["P_" + k[2:]]["parent"]
                    ]
                    for k in names
                ]
            )
            self.net[kind] = (sensor, remap, com, truss, names)
            self.locations.update({k: (kind, i, truss[i]) for i, k in enumerate(names)})
        for label, (tool_path, target) in tools.items():
            role = organs[target]["kind"]
            filter_path = context + "/Sim" + role + "/" + target
            sensor = simview.create_rigid_contact_view(
                tool_path, [filter_path], max_contact_data_count=128
            )
            assert sensor.sensor_count == 1 and sensor.filter_count == 1
            self.pairs[label] = (sensor, target)

    def poll(self):
        positions = {}
        for kind, (sensor, remap, com, truss, names) in self.net.items():
            poses = self.views[kind].get_transforms()[remap]
            xyz = (poses[:, :3] + rotate(poses[:, 3:], com)).cpu().numpy()
            positions[kind] = xyz
            impulse = sensor.get_net_contact_forces(1.0).cpu().numpy()
            ok = np.flatnonzero(np.any(impulse != 0, axis=1))
            if kind != "Truss":
                ok = np.array(
                    [i for i in ok if "F_" + names[i][2:] in self.flexure.fruit_truss],
                    dtype=int,
                )
            arm3 = xyz[ok] - self.flexure.base[truss[ok]]
            np.add.at(
                self.flexure.tilt_impulse, truss[ok], np.cross(arm3, impulse[ok])[:, :2]
            )
            arm = arm3[:, :2]
            np.add.at(
                self.flexure.impulse,
                truss[ok],
                arm[:, 0] * impulse[ok, 1] - arm[:, 1] * impulse[ok, 0],
            )
        for key, sensor, rigid, order in self.surfaces:
            owner = self.flexure.fruit_truss.get(key)
            if owner is None:
                continue
            impulses = sensor.get_net_contact_forces(1.0).cpu().numpy()
            arm3 = (
                rigid.get_transforms()[order, :3].cpu().numpy()
                - self.flexure.base[owner]
            )
            self.flexure.tilt_impulse[owner] += np.cross(arm3, impulses)[:, :2].sum(0)
            arm = arm3[:, :2]
            moment = arm[:, 0] * impulses[:, 1] - arm[:, 1] * impulses[:, 0]
            self.flexure.impulse[owner] += moment.sum()
            self.flexure.surface_moment_impulse[key] = (
                self.flexure.surface_moment_impulse.get(key, 0.0) + np.abs(moment).sum()
            )
        measurements = {}
        for label, (sensor, target) in self.pairs.items():
            force, point, normal, _, counts, starts = sensor.get_contact_data(1.0)
            n = int(counts[0, 0])
            if not n:
                continue
            start = int(starts[0, 0])
            selection = slice(start, start + n)
            imp = (force[selection] * normal[selection]).cpu().numpy()
            measurements[label] = float(np.linalg.norm(imp, axis=1).sum())
            if target not in self.locations:
                continue
            kind, i, truss = self.locations[target]
            if kind != "Truss" and "F_" + target[2:] not in self.flexure.fruit_truss:
                continue
            # Sensor is the tool. Its reaction on the crop has opposite sign.
            offset = point[selection].cpu().numpy() - positions[kind][i]
            self.flexure.tilt_impulse[truss] -= np.cross(offset, imp)[:, :2].sum(0)
            arm = offset[:, :2]
            self.flexure.impulse[truss] -= np.sum(
                arm[:, 0] * imp[:, 1] - arm[:, 1] * imp[:, 0]
            )
        return measurements
