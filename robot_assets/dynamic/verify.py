"""Isaac Lab entry point for the articulated robot and the greenhouse acceptance benches."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--hz", type=int, choices=[480, 960, 1920, 3840], default=960)
parser.add_argument("--plant", default="R02-P03")
parser.add_argument("--duration", type=float, default=5.8)
parser.add_argument(
    "--mode",
    choices=[
        "bench",
        "geometry",
        "probe_scale",
        "plant",
        "material",
        "crop",
        "control",
        "fit_home",
        "balance",
        "whole",
        "sweep",
        "free",
        "posture",
        "clearance",
        "pinch",
        "servo",
    ],
    default="bench",
)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu", headless=True)
args = parser.parse_args()
app = AppLauncher(args).app
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import UsdGeom as G, UsdPhysics as P, PhysxSchema as X
from isaaclab.sim import SimulationCfg, SimulationContext

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("LINKBOT_RESULTS", HERE / "results"))
OUT.mkdir(parents=True, exist_ok=True)
CROP = Path(os.environ.get("LINKBOT_CROP", "/home/descfly/linkagent/physics"))
sys.path.insert(0, str(CROP))
ASSET = str(
    Path(os.environ.get("LINKBOT_ASSET", HERE / "LinkBot_Tomato.usdc")).resolve()
)
D = json.loads((HERE / "parameters.json").read_text())
J = D["joints"]
IDX = torch.tensor([0], dtype=torch.int32)
DT = 1 / args.hz


def dump(name, data):
    (OUT / (name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def ref(stage, path, asset=ASSET, source="/Robot"):
    p = G.Xform.Define(stage, path)
    p.GetPrim().GetReferences().AddReference(asset, source)
    return p


def values(t):
    return t.detach().cpu().numpy().copy()


def snapshot(v):
    return {
        key: values(getattr(v, "get_" + key)())[0].tolist()
        for key in [
            "masses",
            "coms",
            "inertias",
            "dof_limits",
            "dof_stiffnesses",
            "dof_dampings",
            "dof_max_forces",
            "dof_max_velocities",
            "disable_gravities",
            "dof_armatures",
        ]
    }


def analytic(v, meta, poses, masses, coms):
    links = list(meta.link_names)
    world = Rotation.from_quat(poses[:, 3:]).apply(coms[:, :3]) + poses[:, :3]
    parents = {k: val["parent"] for k, val in [(d["child"], d) for d in J.values()]}
    parents.update(left_hand_base_link="L7_Link", right_hand_base_link="R7_Link")
    for n in D["pads"]:
        parents[n + "_pad"] = n

    def below(n, root):
        while n != root and n in parents:
            n = parents[n]
        return n == root

    gravity = {}
    for name, j in J.items():
        cid = links.index(j["child"])
        axis = Rotation.from_quat(poses[cid, 3:]).apply(
            np.fromstring(j["axis_child"], sep=" ")
        )
        ids = [i for i, n in enumerate(links) if below(n, j["child"])]
        tau = (
            np.cross(
                world[ids] - poses[cid, :3],
                masses[ids, None] * np.array([0.0, 0.0, 9.81]),
            ).sum(0)
            @ axis
        )
        gravity[name] = tau
    return gravity


def isolate_no_contact(stage):
    """Retain native articulation/load tensors while removing fixtures from a free-motion test."""
    from pxr import Sdf

    root = stage.GetPrimAtPath("/World/Robot")
    skip = []
    # Skip subtrees once they contain only collider geometry. Rigidbody, mass,
    # joint and drive schemas stay on the fully composed product.
    it = iter(__import__("pxr.Usd", fromlist=["PrimRange"]).PrimRange(root))
    for prim in it:
        if prim.GetName() in ("Colliders", "StaticPedestal") or prim.HasAPI(
            P.CollisionAPI
        ):
            skip.append(prim.GetPath())
            it.PruneChildren()
    with Sdf.ChangeBlock():
        layer = stage.GetEditTarget().GetLayer()
        for path in skip:
            Sdf.CreatePrimInLayer(layer, path).active = False
    return len(skip)


def bench(sim):
    stage = sim.stage
    ref(stage, "/World/Robot")
    authored = {
        k: sum(p.HasAPI(a) for p in stage.Traverse())
        for k, a in [("bodies", P.RigidBodyAPI), ("colliders", P.CollisionAPI)]
    }
    if os.environ.get("LINKBOT_FREE_FIXTURE") == "1":
        authored["isolated_collision_subtrees"] = isolate_no_contact(stage)
    sim.reset()
    v = sim.physics_sim_view.create_articulation_view("/World/Robot")
    assert v.count == 1
    meta = v.shared_metatype
    names = list(meta.dof_names)
    links = list(meta.link_names)
    assert set(links) == set(D["rigid_bodies"]) and set(names) == set(J) | {
        x + "_compliance" for x in D["pads"]
    }
    active = [n for n, j in J.items() if not j["mimic"]]
    passive = [n for n, j in J.items() if j["mimic"]]
    tag = "bench" + str(args.hz)
    initial = snapshot(v)
    q0 = np.array([J.get(n, {}).get("home_rad", 0.0) for n in names])

    def write(q):
        v.set_dof_position_targets(torch.tensor(q[None], dtype=torch.float32), IDX)

    def init(q):
        u = torch.tensor(q[None], dtype=torch.float32)
        v.set_dof_positions(u, IDX)
        v.set_dof_velocities(torch.zeros_like(u), IDX)
        write(q)

    def followers(q):
        for n in passive:
            mm = J[n]["mimic"]
            q[names.index(n)] = q[names.index(mm["joint"])] * float(
                mm["multiplier"]
            ) + float(mm["offset"])
        return q

    init(followers(q0))
    sim.step(render=False)
    after = snapshot(v)
    print(
        "Native links/dofs",
        len(links),
        len(names),
        "initial q",
        v.get_dof_positions()[0, :10],
        flush=True,
    )
    traces = []
    legs = []

    def record(target):
        assert torch.isfinite(v.get_dof_positions()).all(), ("instability", len(traces))
        traces.append(
            np.array(
                [
                    target,
                    values(v.get_dof_positions())[0],
                    values(v.get_dof_velocities())[0],
                    values(v.get_dof_projected_joint_forces())[0],
                ]
            )
        )

    def hold(q, sec):
        write(q)
        for _ in range(round(sec * args.hz)):
            sim.step(render=False)
            record(q)

    center = q0.copy()
    for n in active:
        i = names.index(n)
        l, u = J[n]["lower_rad"], J[n]["upper_rad"]
        center[i] = np.clip(center[i], l + 0.10, u - 0.10)
    followers(center)
    hold(center, 0.45)
    # One joint commanded at a time. Returning to the baseline exercises both directions.
    for n in active:
        if len(legs) % 8 == 0:
            print("axis test", len(legs), flush=True)
        i = names.index(n)
        q = center.copy()
        l, u = J[n]["lower_rad"], J[n]["upper_rad"]
        q[i] += 0.09 if u - center[i] >= 0.095 else -0.09
        first = len(traces)
        hold(followers(q), 0.27)
        mid = len(traces)
        hold(center, 0.30)
        legs.append([n, first, mid, len(traces)])
    static = []
    mass = v.get_masses().clone()
    load_id = links.index("R7_Link")
    for num, (shoulder, elbow) in enumerate([(0.0, 0.0), (-0.85, 1.0), (0.60, -0.80)]):
        q = center.copy()
        q[names.index("R1_Joint")] = shoulder
        q[names.index("R4_Joint")] = elbow
        for payload in [0.0, 0.5]:
            m = mass.clone()
            m[0, load_id] += payload
            v.set_masses(m, IDX)
            init(q)
            hold(q, 0.75)
            poses = values(v.get_link_transforms())[0]
            com = values(v.get_coms())[0]
            analytic_tau = analytic(v, meta, poses, values(m)[0], com)
            measured = values(v.get_dof_projected_joint_forces())[0]
            engine = values(v.get_gravity_compensation_forces())[0]
            inc = values(v.get_link_incoming_joint_force())[0]
            drive_torque = np.clip(
                (q - values(v.get_dof_positions())[0])
                * values(v.get_dof_stiffnesses())[0]
                - values(v.get_dof_velocities())[0] * values(v.get_dof_dampings())[0],
                -values(v.get_dof_max_forces())[0],
                values(v.get_dof_max_forces())[0],
            )
            static.append(
                dict(
                    servo_torque={
                        n: float(drive_torque[names.index(n)]) for n in active
                    },
                    posture=num,
                    payload_kg=payload,
                    pose=poses.tolist(),
                    q=values(v.get_dof_positions())[0].tolist(),
                    analytic=analytic_tau,
                    solver_gravity={n: float(engine[names.index(n)]) for n in J},
                    projected={n: float(measured[names.index(n)]) for n in J},
                    incoming=inc.tolist(),
                )
            )
    v.set_masses(mass, IDX)
    inertial = impulse_checks(sim, v, meta, center, init, names, links)
    during = snapshot(v)
    trace = np.array(traces)
    np.savez_compressed(
        OUT / (tag + ".npz"), names=names, links=links, dt=DT, trace=trace
    )
    motion = {}
    for n, start, mid, end in legs:
        i = names.index(n)
        a, b, c = trace[[start - 1, mid - 1, end - 1], 1, i]
        requested = trace[mid - 1, 0, i] - trace[start - 1, 0, i]
        motion[n] = dict(
            requested_rad=float(requested),
            out_rad=float(b - a),
            return_rad=float(c - b),
            both_directions=bool(
                (b - a) / requested > 0.25 and (c - b) / requested < -0.25
            ),
        )
    mismatch = {}
    for n in passive:
        mm = J[n]["mimic"]
        err = (
            trace[:, 1, names.index(n)]
            - float(mm["multiplier"]) * trace[:, 1, names.index(mm["joint"])]
            - float(mm["offset"])
        )
        mismatch[n] = float(max(abs(err)))
    report = dict(
        asset_sha256=__import__("hashlib").sha256(Path(ASSET).read_bytes()).hexdigest(),
        solver=os.environ.get("LINKBOT_SOLVER", "1"),
        hz=args.hz,
        names=names,
        links=links,
        active=active,
        passive=passive,
        authored=authored,
        after_reset=initial,
        after_first_step=after,
        in_motion_restored=during,
        legs=legs,
        motion=motion,
        mimic_max_rad=mismatch,
        static=static,
        impulse=inertial,
    )
    dump(tag, report)
    print(
        "Moves",
        sum(x["both_directions"] for x in motion.values()),
        "/",
        len(active),
        "max mimic",
        max(mismatch.values()),
        flush=True,
    )


def impulse_checks(sim, v, meta, center, init, names, links):
    # Difference of two free accelerations from the same q,v, one with a 1-step torque.
    # A native mass matrix is cross-checked by independent rigid-body kinetic energy.
    old_k = v.get_dof_stiffnesses().clone()
    old_d = v.get_dof_dampings().clone()
    gravity = v.get_disable_gravities().clone()
    fr = v.get_dof_friction_properties().clone()
    v.set_disable_gravities(torch.ones_like(gravity), IDX)
    v.set_dof_stiffnesses(torch.zeros_like(old_k), IDX)
    v.set_dof_dampings(torch.zeros_like(old_d), IDX)
    v.set_dof_friction_properties(torch.zeros_like(fr), IDX)
    # Use an interior joint pose for the free-response reference.
    q = center.copy()
    for n, j in J.items():
        if not j["mimic"]:
            if n.endswith("thumb_joint0"):
                q[names.index(n)] = np.clip(0.45, j["lower_rad"], j["upper_rad"])
            if n.endswith("thumb_joint2"):
                q[names.index(n)] = 0.38
            if n.endswith(
                tuple(k + "_joint1" for k in ("index", "middle", "ring", "little"))
            ):
                q[names.index(n)] = 0.36
    for n, j in J.items():
        if j["mimic"]:
            m = j["mimic"]
            q[names.index(n)] = q[names.index(m["joint"])] * float(
                m["multiplier"]
            ) + float(m["offset"])
    out = []
    for joint, tau in [
        ("L1_Joint", 1.0),
        ("R4_Joint", 1.0),
        ("right_hand_index_joint3", 0.03),
        ("left_hand_index_joint3", 0.03),
    ]:
        responses = []
        for f in (0.0, tau, -tau):
            init(q)
            torque = torch.zeros_like(old_k)
            torque[0, names.index(joint)] = f
            v.set_dof_actuation_forces(torque, IDX)
            sim.step(render=False)
            responses.append(values(v.get_dof_velocities())[0] / DT)
        M = values(v.get_generalized_mass_matrices())[0] + np.diag(
            values(v.get_dof_armatures())[0]
        )
        # A maps admissible independent velocities to all coordinates, including passive gears.
        independent = [n for n in names if not J.get(n, {}).get("mimic")]
        A = np.zeros((len(names), len(independent)))
        for i, n in enumerate(names):
            m = J.get(n, {}).get("mimic")
            A[i, independent.index(m["joint"] if m else n)] = (
                float(m["multiplier"]) if m else 1.0
            )
        load = np.eye(len(names))[names.index(joint)] * tau
        predicted = A @ np.linalg.solve(A.T @ M @ A, A.T @ load)
        measured = (responses[1] - responses[2]) * 0.5
        linkj = J[joint]
        driver = linkj["mimic"]["joint"] if linkj["mimic"] else joint
        ix = names.index(driver)
        out.append(
            dict(
                joint=joint,
                torque_Nm=tau,
                driver=driver,
                dt=DT,
                observed_accel=float(measured[ix]),
                predicted_accel=float(predicted[ix]),
                raw_accels=[a.tolist() for a in responses],
                full_prediction=predicted.tolist(),
            )
        )
    v.set_dof_actuation_forces(torch.zeros_like(old_k), IDX)
    v.set_dof_stiffnesses(old_k, IDX)
    v.set_dof_dampings(old_d, IDX)
    v.set_disable_gravities(gravity, IDX)
    v.set_dof_friction_properties(fr, IDX)
    init(center)
    return out


def main():
    cfg = SimulationCfg(dt=DT, device="cpu", enable_scene_query_support=True)
    cfg.physx.solver_type = int(os.environ.get("LINKBOT_SOLVER", "1"))
    cfg.physx.min_velocity_iteration_count = int(
        os.environ.get("LINKBOT_VEL_ITERS", "0")
    )
    cfg.physx.friction_offset_threshold = 0.001
    cfg.physx.friction_correlation_distance = float(
        os.environ.get("LINKBOT_FRICTION_CORRELATION", ".001")
    )
    cfg.physx.enable_external_forces_every_iteration = True
    sim = SimulationContext(cfg)
    sim.carb_settings.set_bool("/physics/disableContactProcessing", False)
    if os.environ.get("LINKBOT_FRICTION_TYPE"):
        scene = next(p for p in sim.stage.Traverse() if p.IsA(P.Scene))
        X.PhysxSceneAPI.Apply(scene).CreateFrictionTypeAttr(
            os.environ["LINKBOT_FRICTION_TYPE"]
        )
    if args.mode == "servo":
        import servos

        servos.run(sim, sys.modules[__name__])
    elif args.mode == "plant":
        import greenhouse_robot

        greenhouse_robot.plant_check(sim, sys.modules[__name__])
    elif args.mode == "probe_scale":
        import probe_scale

        probe_scale.run(sim, sys.modules[__name__])
    elif args.mode == "pinch":
        import pinch

        pinch.run(sim, sys.modules[__name__])
    elif args.mode == "bench":
        bench(sim)
    else:
        import experiments

        getattr(experiments, "crop" if args.mode == "control" else args.mode)(
            sim, sys.modules[__name__]
        )


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
app.close(skip_cleanup=True)
