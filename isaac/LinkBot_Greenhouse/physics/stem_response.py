"""Calibrated axial spring and relative shaft twist for tomato abscission joints."""

import json
from pathlib import Path
import numpy as np
from pxr import Gf, UsdPhysics as P

HERE = Path(__file__).resolve().parent
MODEL = json.loads((HERE / "harvest_parameters.json").read_text())


def configure_joint(prim, shaft, rest_deg):
    from scipy.spatial.transform import Rotation

    axis = np.array(shaft, dtype=float)
    axis /= np.linalg.norm(axis)
    frame = Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*axis)).GetQuat()
    q = Gf.Quatf(frame.GetReal(), Gf.Vec3f(*frame.GetImaginary()))
    joint = P.Joint(prim)
    joint.CreateLocalRot0Attr(q)
    joint.CreateLocalRot1Attr(q)
    local = Rotation.from_quat([*frame.GetImaginary(), frame.GetReal()]).inv().apply(rest_deg)
    for n, angle in zip(("rotX", "rotY", "rotZ"), local):
        drive = P.DriveAPI.Get(prim, n)
        drive.CreateTargetPositionAttr(float(angle))
        if n == "rotX":
            prim.RemoveAPI(P.LimitAPI, n)
            drive.CreateStiffnessAttr(0.0)  # Continuous torsion is integrated across full revolutions.
            drive.CreateDampingAttr(0.0006 * np.pi / 180)
    for n in ("transX", "transY", "transZ"):
        limit = P.LimitAPI.Get(prim, n)
        limit.CreateLowAttr(-0.012)
        limit.CreateHighAttr(0.012)
        drive = P.DriveAPI.Apply(prim, n)
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(MODEL["axial_stiffness_N_m"])
        drive.CreateDampingAttr(10.0)
    # Section failure is evaluated from positive tensile strain and shaft twist.
    # Retain a separate high overload limit for off-axis solver reactions.
    joint.CreateBreakForceAttr(float(joint.GetBreakForceAttr().Get()) * 1.6)
