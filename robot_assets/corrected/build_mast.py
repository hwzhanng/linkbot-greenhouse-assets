"""Optional compliant fixed workcell: a tube's coupled tip displacement and slope."""

import json, math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom as G, UsdPhysics as P

ROOT = Path(__file__).resolve().parent


def inertia_shift(m, x):
    return m * (np.dot(x, x) * np.eye(3) - np.outer(x, x))


def author_mass(p, m, c, I):
    a = P.MassAPI.Apply(p)
    eig, V = np.linalg.eigh(I)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1
    assert eig.min() > 0
    q = Rotation.from_matrix(V).as_quat()
    a.CreateMassAttr(float(m))
    a.CreateCenterOfMassAttr(Gf.Vec3f(*c))
    a.CreateDiagonalInertiaAttr(Gf.Vec3f(*eig))
    a.CreatePrincipalAxesAttr(Gf.Quatf(q[3], Gf.Vec3f(*q[:3])))


def build():
    cfg = json.loads((ROOT / "rebuilt/mass_model.json").read_text())
    z = np.array(cfg["column_bounds_m"])
    b, h, L = z[1] - z[0]
    t = 0.003
    E = 200e9
    nu = 0.30
    Ix = (b * h**3 - (b - 2 * t) * (h - 2 * t) ** 3) / 12
    Iy = (h * b**3 - (h - 2 * t) * (b - 2 * t) ** 3) / 12
    area = b * h - (b - 2 * t) * (h - 2 * t)
    torsion_J = 4 * ((b - t) * (h - t)) ** 2 * t / (2 * (b + h - 2 * t))
    linear = [12 * E * Iy / L**3, 12 * E * Ix / L**3, E * area / L]
    angular = [E * Ix / L, E * Iy / L, (E / (2 * (1 + nu))) * torsion_J / L]
    C = (z[0] + z[1]) / 2
    stage = Usd.Stage.CreateNew(str(ROOT / "robot/compliant_mast.usda"))
    root = G.Xform.Define(stage, "/Robot").GetPrim()
    root.GetReferences().AddReference("LinkBot_Tomato.usdc")
    stage.SetDefaultPrim(root)
    G.SetStageUpAxis(stage, "Z")
    G.SetStageMetersPerUnit(stage, 1.0)
    stage.OverridePrim("/Robot/Joints/Mount").SetActive(False)
    fixed = G.Xform.Define(stage, "/Robot/PedestalCarrier").GetPrim()
    P.RigidBodyAPI.Apply(fixed).CreateKinematicEnabledAttr(True)
    base = cfg["revised_base"]
    M = base["mass"]
    c = np.array(base["com"])
    I = np.array(base["inertia"])
    m = cfg["extra_column_kg"] * 0.5
    upper = (C + z[1]) * 0.5
    dims = np.array([b, h, L / 2])
    Iu = np.diag(m * (np.sum(dims**2) - dims**2) / 12)
    fixed_com = (M * c - m * upper) / (M - m)
    If = (
        I
        + inertia_shift(M, c)
        - Iu
        - inertia_shift(m, upper)
        - inertia_shift(M - m, fixed_com)
    )
    author_mass(stage.GetPrimAtPath("/Robot/base_link"), m, upper, Iu)
    author_mass(fixed, M - m, fixed_com, If)
    # Whole CAD shell is a single authored drawing. Split the collision pieces at the shoulder support.
    stage.OverridePrim("/Robot/StaticPedestal").SetActive(False)
    pieces = Usd.Stage.Open(str(ROOT / "robot/base_support.usdc"))
    pools = {}
    for parent in ("/Robot/base_link", "/Robot/PedestalCarrier"):
        p = stage.DefinePrim(parent + "/BaseCollisions", "Xform")
        p.GetReferences().AddReference("base_support.usdc")
        pools[parent] = p
    for piece in pieces.GetDefaultPrim().GetChildren():
        if not piece.IsA(G.Mesh):
            continue
        pts = np.asarray(G.Mesh(piece).GetPointsAttr().Get())
        center = (pts.min(0) + pts.max(0)) / 2
        hide = "/Robot/PedestalCarrier" if center[2] > C[2] else "/Robot/base_link"
        stage.OverridePrim(hide + "/BaseCollisions/" + piece.GetName()).SetActive(False)
    j = P.Joint.Define(stage, "/Robot/Joints/MastFlexure")
    j.CreateBody0Rel().SetTargets(["/Robot/PedestalCarrier"])
    j.CreateBody1Rel().SetTargets(["/Robot/base_link"])
    j.CreateLocalPos0Attr(Gf.Vec3f(*C))
    j.CreateLocalPos1Attr(Gf.Vec3f(*C))
    j.CreateExcludeFromArticulationAttr(True)
    j.CreateCollisionEnabledAttr(False)
    for n, k in zip(
        ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"), linear + angular
    ):
        d = P.DriveAPI.Apply(j.GetPrim(), n)
        d.CreateTypeAttr("force")
        rotational = n.startswith("rot")
        d.CreateStiffnessAttr(float(math.radians(k) if rotational else k))
        damping = 1.4 * math.sqrt((3.0 if rotational else 19.0) * k)
        d.CreateDampingAttr(math.radians(damping) if rotational else damping)
    stage.GetRootLayer().Save()
    (ROOT / "results/mast_model.json").write_text(
        json.dumps(
            dict(
                young_Pa=E,
                poisson=nu,
                wall_m=t,
                height_m=L,
                outer_width_m=b,
                outer_depth_m=h,
                Ix_m4=Ix,
                Iy_m4=Iy,
                angular_Nm_rad=angular,
                linear_N_m=linear,
                kinematic_mass_kg=M - m,
                moving_root_mass_kg=m,
                tip=z[1].tolist(),
                mid=C.tolist(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
