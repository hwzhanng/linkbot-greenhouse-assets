"""Loaded closed-loop ramp, reversal and torque saturation using native SI drives."""

import numpy as np
from robot import Robot, spawn


def run(sim, b):
    spawn(sim.stage)
    sim.reset()
    robot = Robot(sim)
    robot.reset()
    v = robot.view
    names = list(v.shared_metatype.dof_names)
    active = [
        "L1_Joint",
        "R4_Joint",
        "left_hand_index_joint1",
        "right_hand_index_joint1",
    ]
    slots = [names.index(n) for n in active]
    active_slots = [robot.active.index(n) for n in active]
    limits = b.values(v.get_dof_max_forces())[0, slots]
    k = b.values(v.get_dof_stiffnesses())[0, slots]
    c = b.values(v.get_dof_dampings())[0, slots]
    reference = robot.home.clone()
    times = [0, 0.25, 0.65, 1.05, 1.50, 1.90, 2.25, 2.26, 2.50, 2.51, 2.9]
    amplitudes = [0, 0, 0.14, 0.14, -0.08, -0.08, 0, 0.20, 0.20, 0, 0]
    trace = []
    for i in range(round(2.9 * b.args.hz)):
        t = i / b.args.hz
        q = reference.clone()
        q[active_slots] += float(np.interp(t, times, amplitudes))
        robot.command(q)
        sim.step(render=False)
        qq = b.values(v.get_dof_positions())[0, slots]
        vv = b.values(v.get_dof_velocities())[0, slots]
        target = np.clip(
            b.values(q)[active_slots],
            b.values(robot.lower)[active_slots],
            b.values(robot.upper)[active_slots],
        )
        demand = k * (target - qq) - c * vv
        trace.append(
            np.stack([target, qq, vv, np.clip(demand, -limits, limits), demand])
        )
    a = np.array(trace)
    out = []
    for j, name in enumerate(active):
        rr = a[:, :, j]
        out.append(
            dict(
                joint=name,
                limit_Nm=float(limits[j]),
                peak_speed_rad_s=float(max(abs(rr[:, 2]))),
                max_drive_estimate_Nm=float(max(abs(rr[:, 3]))),
                saturation_s=float(
                    np.count_nonzero(abs(rr[:, 4]) >= limits[j]) / b.args.hz
                ),
                net_actuator_work_J=float(np.sum(rr[:, 2] * rr[:, 3]) / b.args.hz),
                error_rms_rad=float(np.sqrt(np.mean((rr[:, 1] - rr[:, 0]) ** 2))),
            )
        )
    tag = "servo" + str(b.args.hz)
    np.savez_compressed(
        b.OUT / (tag + ".npz"),
        data=a,
        names=active,
        fields=[
            "target_rad",
            "angle_rad",
            "speed_rad_s",
            "capped_drive_estimate_Nm",
            "uncapped_drive_estimate_Nm",
        ],
    )
    b.dump(tag, out)
