"""Compose the full greenhouse around the two simulated work areas."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

HERE = Path(__file__).resolve().parent
scenes = HERE / "scenes"
parser = argparse.ArgumentParser()
parser.add_argument("--rigid-baseline", action="store_true")
rigid = parser.parse_args().rigid_baseline
stage = Usd.Stage.CreateNew(str(scenes/("greenhouse_rigid.usda" if rigid else "greenhouse.usda")))
root = UsdGeom.Xform.Define(stage, "/Greenhouse")
stage.SetDefaultPrim(root.GetPrim())
UsdGeom.SetStageMetersPerUnit(stage, 1)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
assets = {"Context": ["canopy_physics.usdc", "greenhouse_botanical.usdc"], "Station": ["sorting.usdc"]}
if rigid:
    assets.update(Context=["greenhouse_background.usdc"], Picking=["greenhouse_pick.usdc"])
for name, files in assets.items():
    node = UsdGeom.Xform.Define(stage, "/Greenhouse/"+name)
    for file in files:
        node.GetPrim().GetReferences().AddReference("./"+file)
    if name == "Station":
        matrix = np.array(json.loads((HERE/"build/station_placement.json").read_text()))
        node.MakeMatrixXform().Set(Gf.Matrix4d(matrix.T.tolist()))
ctx = stage.GetPrimAtPath("/Greenhouse/Context")
# Blender's transparent shader mix is lost on export. Use the middle of the
# authored transparency ramp (0.63, 0.76, 0.83) for the portable preview shader.
film = UsdShade.Material.Get(stage, ctx.GetPath().AppendPath("_materials/Cladding___diffuse_UV_stabilised_polythene"))
shader, _, _ = film.ComputeSurfaceSource()
shader.GetInput("opacity").Set(0.24)
ramps = json.loads((HERE/"build/leaf_pigment_ramps.json").read_text())
materials = stage.GetPrimAtPath(ctx.GetPath().AppendChild("_materials"))
for material in materials.GetChildren():
    if not material.GetName().startswith("Leaflet_"):
        continue
    leaf, _, _ = UsdShade.Material(material).ComputeSurfaceSource()
    tex = leaf.GetInput("diffuseColor").GetConnectedSources()[0][0].source
    texture_path = Path(tex.GetInput("file").Get().resolvedPath)
    ramp = np.asarray(ramps[texture_path.stem])
    srgb = np.where(ramp <= .0031308, 12.92*ramp, 1.055*ramp**(1/2.4) - .055)
    color_table = np.uint8(np.rint(255*srgb.clip(0, 1)))
    with Image.open(texture_path) as pigment:
        color = color_table[np.asarray(pigment.convert("L"))]
    albedo = texture_path.with_name(texture_path.stem.replace("pigment", "albedo") + ".png")
    Image.fromarray(color).save(albedo)
    tex.GetInput("file").Set(Sdf.AssetPath("./textures/" + albedo.name))
    tex.GetInput("sourceColorSpace").Set("sRGB")
    # The source relief is scalar bump height. Direct RGB normal interpretation
    # in the exported preview shader distorts the leaf normals.
    leaf.GetInput("normal").DisconnectSource()
prefixes = ("Floor___", "Packing_slab", "Packing_entrance", "Crop_aisle", "Portal_", "Service_portal",
            "End_frame", "Foundation_", "End_wall_", "Sidewall_", "Roof_membrane")
if not rigid:
    prefixes += ("Coir_slab_", "Drain_trough_", "Trestles_")
for obj in ctx.GetChildren():
    if obj.GetName().startswith(prefixes):
        for prim in Usd.PrimRange(obj):
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
if not rigid:
    parameters=json.loads((HERE/"canopy_parameters.json").read_text())
    parts=json.loads((HERE/"build/sorting.json").read_text())
    # Apply the same maturity-density estimates to all 36 detached fruits.
    station=stage.GetPrimAtPath("/Greenhouse/Station")
    base_density=json.loads((HERE/"parameters.json").read_text())["density_kg_m3"]
    for name,data in parts["bodies"].items():
        prim=stage.GetPrimAtPath(station.GetPath().AppendPath("Fruit/"+Tf.MakeValidIdentifier(name)))
        body=UsdPhysics.MassAPI(prim)
        factor=parameters["fruit_density_kg_m3"][data["maturity"]]/base_density
        body.GetMassAttr().Set(body.GetMassAttr().Get()*factor)
        body.GetDiagonalInertiaAttr().Set(body.GetDiagonalInertiaAttr().Get()*factor)
    from fruit_elasticity import author_contacts
    from fruit_contact import SKIN_STATIC, SKIN_DYNAMIC, PADS, counterpart, finger_material, material_coefficients
    for label in PADS:
        finger_material(stage,"/Greenhouse/HandMaterials/"+label,label)
    crop_contact=stage.GetPrimAtPath("/Greenhouse/Context/CropContact")
    material_coefficients(crop_contact,SKIN_STATIC,SKIN_DYNAMIC)
    records = json.loads((HERE/"build/canopy_organs.json").read_text())
    author_contacts(stage, "/Greenhouse/Context", (
        (["/Greenhouse/Context/SimFruit/"+key+"/Contacts/Skin"], record["maturity"],record["id"])
        for key, record in records.items() if record["kind"] == "Fruit"), parameters)
    author_contacts(stage, "/Greenhouse/Station", (
        ([p.GetPath() for p in stage.GetPrimAtPath(station.GetPath().AppendPath(
             "Fruit/"+Tf.MakeValidIdentifier(name))).GetChildren() if p.GetName().startswith("SkinCollider")],
         record["maturity"],name) for name, record in parts["bodies"].items()), parameters)
    surfaces={}
    for label,mu in parameters["station_contact_static_friction"].items():
        material=counterpart(stage,"/Greenhouse/Station/Surface_"+label,mu,mu*parameters["sliding_to_static_ratio"])
        UsdPhysics.MaterialAPI(material.GetPrim()).CreateRestitutionAttr(parameters["restitution"])
        surfaces[label]=material
    descriptors={part["name"]:" ".join(part["materials"]).lower() for part in parts["parts"]}
    for prim in stage.GetPrimAtPath("/Greenhouse/Station/Fixture").GetChildren():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        label=descriptors.get(prim.GetDisplayName(),"")+" "+prim.GetDisplayName().lower()
        surface="metal"
        if any(word in label for word in ("rubber","matte silicone","inspection mat","elastomer","anti-slip")):surface="rubber"
        elif any(word in label for word in ("plastic","polypropylene","hdpe","crate","polyethylene")):surface="polymer"
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(surfaces[surface],materialPurpose="physics")
stage.GetRootLayer().Save()
_, _, missing = UsdUtils.ComputeAllDependencies(stage.GetRootLayer().identifier)
assert not missing, missing
