"""Build the corrected full greenhouse and update the isolated 70 kg articulated asset."""

from pathlib import Path
import json
import math
from pxr import Sdf, Usd, UsdPhysics as P, UsdShade

ROOT = Path(__file__).resolve().parent
C = ROOT / "physics"
R = ROOT / "robot"


def prop(p, name, v):
    p.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(float(v))


def robot():
    stage = Usd.Stage.Open(str(R / "LinkBot_Tomato.usdc"))
    spec = json.loads((R / "parameters.json").read_text())
    for name, row in spec["joints"].items():
        p = stage.GetPrimAtPath("/Robot/Joints/" + name)
        p.AddAppliedSchema("PhysxJointAxisAPI:angular")
        prefix = "physxJointAxis:angular:"
        dynamic = row["urdf_coulomb_nm"]
        # Breakaway uplift is an explicit prior; angular USD damping is per degree.
        static = dynamic * 1.15
        viscous = row["urdf_viscous_nm_s_rad"]
        for field, v in (
            ("dynamicFrictionEffort", dynamic),
            ("staticFrictionEffort", static),
            ("viscousFrictionCoefficient", math.radians(viscous)),
            ("armature", row["armature_kg_m2"]),
            ("maxJointVelocity", math.degrees(row["velocity_limit_rad_s"])),
        ):
            prop(p, prefix + field, v)
        prop(p, "physxJoint:jointFriction", 0)
        row.update(
            static_friction_Nm=static,
            dynamic_friction_Nm=dynamic,
            viscous_friction_Nm_s_rad=viscous,
            physx_joint_friction_coefficient=0.0,
        )
    for p in stage.GetPrimAtPath("/Robot").GetChildren():
        if p.GetName().endswith("_pad"):
            for shape in Usd.PrimRange(p):
                if shape.HasAPI(P.CollisionAPI):
                    prop(shape, "physxCollision:torsionalPatchRadius", 0.004)
                    prop(shape, "physxCollision:minTorsionalPatchRadius", 0.0005)
    stage.GetRootLayer().Save()
    (R / "parameters.json").write_text(json.dumps(spec, indent=2) + "\n")


def greenhouse():
    scene = C / "scenes/greenhouse_hand.usda"
    stage = Usd.Stage.Open(str(scene))
    # Author a thin common layer. The dry reference fruit sectors retain their original material.
    out = C / "scenes/harvest_contact.usdc"
    layer = (
        Sdf.Layer.FindOrOpen(str(out))
        if out.exists()
        else Sdf.Layer.CreateNew(str(out))
    )
    if (
        not out.name in stage.GetRootLayer().subLayerPaths
        and "./" + out.name not in stage.GetRootLayer().subLayerPaths
    ):
        stage.GetRootLayer().subLayerPaths.insert(1, "./" + out.name)
    with Usd.EditContext(stage, layer):
        from physics.substrate import bind_substrates

        bind_substrates(stage, "/Greenhouse/Context")
        for kind, mu in (
            ("Leaf", (0.18, 0.14)),
            ("Branch", (0.28, 0.21)),
            ("Pedicel", (0.25, 0.19)),
            ("Truss", (0.28, 0.21)),
        ):
            mat = UsdShade.Material.Define(stage, "/Greenhouse/HandMaterials/" + kind)
            api = P.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(mu[0])
            api.CreateDynamicFrictionAttr(mu[1])
            api.CreateRestitutionAttr(0.04)
            group = stage.GetPrimAtPath("/Greenhouse/Context/Sim" + kind)
            UsdShade.MaterialBindingAPI.Apply(group).Bind(
                mat, UsdShade.Tokens.strongerThanDescendants, "physics"
            )
        for kind in ("Branch", "Truss", "Leaf", "Fruit", "Pedicel"):
            for body in stage.GetPrimAtPath(
                "/Greenhouse/Context/Sim" + kind
            ).GetChildren():
                body.GetAttribute("physxRigidBody:solverVelocityIterationCount").Set(0)
    layer.Save()
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    robot()
    greenhouse()
