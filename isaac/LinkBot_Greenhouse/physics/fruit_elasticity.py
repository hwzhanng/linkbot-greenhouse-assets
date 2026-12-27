"""Author the fast fruit colliders and the parameters shared with the detailed surface."""
from pxr import Sdf, Tf, UsdPhysics, UsdShade
from fruit_contact import CONFIG, STIFFNESS, individual, skin_material


def author_contacts(stage, parent, bodies, parameters):
    for paths, maturity, *ids in bodies:
        fid = ids[0] if ids else None
        profile = individual(maturity,fid)
        label = Tf.MakeValidIdentifier(fid or maturity)
        mat = UsdShade.Material.Define(stage,parent+"/FruitMaterials/"+label)
        prim=mat.GetPrim()
        api=skin_material(prim,profile)
        api.CreateRestitutionAttr(0.)
        for name,value in (("physxMaterial:compliantContactStiffness",2000*profile.k_low),
                           ("physxMaterial:compliantContactDamping",CONFIG["contact_damping_Ns_m"]),
                           ("crop:plateStiffnessNPerMm",profile.k_low),
                           ("crop:plateStiffness20NNPerMm",profile.k_high),
                           ("crop:surfaceFrictionFactor",profile.friction_factor)):
            prim.CreateAttribute(name,Sdf.ValueTypeNames.Float).Set(float(value))
        if fid:
            prim.CreateAttribute("crop:fruitId",Sdf.ValueTypeNames.String).Set(fid)
        for path in paths:
            collider=stage.GetPrimAtPath(path)
            if not collider.HasAPI(UsdPhysics.CollisionAPI):
                raise ValueError(f"Missing fruit skin collider at {path}")
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(mat,materialPurpose="physics")
