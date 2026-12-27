"""Build the full-canopy physics layer. All body frames are unscaled, in world axes."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics as P, UsdShade
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
import trimesh
from build_usd import attr, triangle_mesh, vec, limited_hull

here=Path(__file__).resolve().parent
cfg=json.loads((here/"canopy_parameters.json").read_text())
organs=json.loads((here/"build/canopy_organs.json").read_text())
arrays=np.load(here/"build/canopy_templates.npz")
scenes=here/"scenes"
stage=Usd.Stage.CreateNew(str(scenes/"canopy_physics.usdc"))
root=UsdGeom.Xform.Define(stage,"/Context")
stage.SetDefaultPrim(root.GetPrim())
UsdGeom.SetStageMetersPerUnit(stage,1)
UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
P.SetStageKilogramsPerUnit(stage,1)
mat=UsdShade.Material.Define(stage,"/Context/CropContact")
material=P.MaterialAPI.Apply(mat.GetPrim())
material.CreateStaticFrictionAttr(cfg["contact_static_friction"])
material.CreateDynamicFrictionAttr(cfg["contact_dynamic_friction"])
material.CreateRestitutionAttr(cfg["restitution"])
support=UsdGeom.Xform.Define(stage,"/Context/TrellisSupport")
P.RigidBodyAPI.Apply(support.GetPrim()).CreateKinematicEnabledAttr(True)
models={}
values={}
boxes=[]
def path(key):
    return "/Context/Sim"+organs[key]["kind"]+"/"+key
def shape_setup(shape):
    prim=shape.GetPrim()
    shape.CreatePurposeAttr("guide")
    P.CollisionAPI.Apply(prim)
    prim.AddAppliedSchema("PhysxCollisionAPI")
    attr(prim,"physxCollision:contactOffset",Sdf.ValueTypeNames.Float,cfg["contact_offset_m"])
    attr(prim,"physxCollision:restOffset",Sdf.ValueTypeNames.Float,cfg["rest_offset_m"])
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,materialPurpose="physics")
def convex(loc,points):
    h=ConvexHull(points)
    p=points[h.vertices]
    h=ConvexHull(p)
    f=h.simplices.copy()
    flip=(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])*h.equations[:,:3]).sum(1)<0
    f[flip]=f[flip,::-1]
    mesh=triangle_mesh(stage,loc,p,f)
    shape_setup(mesh)
    P.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return p
def capsule(loc,a,b,r):
    diff=b-a
    cap=UsdGeom.Capsule.Define(stage,loc)
    cap.CreateRadiusAttr(float(r))
    cap.CreateHeightAttr(float(np.linalg.norm(diff)))
    cap.CreateAxisAttr("Z")
    cap.AddTranslateOp().Set(Gf.Vec3d(*((a+b)/2)))
    cap.AddOrientOp().Set(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0,0,1),Gf.Vec3d(*diff)).GetQuat()))
    shape_setup(cap)
def rod_mass(line,radii,density):
    ds=np.linalg.norm(np.diff(line,axis=0),axis=1)
    rs=(radii[:-1]+radii[1:])/2
    return (line[1:]+line[:-1])/2,np.pi*ds*rs**2*density
def particle_properties(pts,w):
    m=w.sum()
    center=np.average(pts,axis=0,weights=w)
    u=pts-center
    cov=(u.T*w)@u
    return m,center,np.trace(cov)*np.eye(3)-cov
def prototype(key,kind):
    p=arrays[key+"p"].astype(float)
    base="/Context/ShapeLibrary/"+key
    stage.CreateClassPrim(base)
    hulls=[]
    if kind=="Fruit":
        fruit=trimesh.Trimesh(p,arrays[key+"t"],process=False)
        fruit.remove_unreferenced_vertices()
        assert fruit.is_watertight and fruit.volume>0
        # One local convex body per specimen, supporting points include actual lobes.
        shell,_,_=limited_hull(fruit.vertices*.04)
        hulls.append(convex(base+"/Skin",shell/.04))
        return hulls,fruit.volume,fruit.center_mass,fruit.moment_inertia,None
    rings=p[:240].reshape(24,10,3)
    line=rings.mean(1)
    radii=np.linalg.norm(rings-line[:,None],axis=2).mean(1)
    pts,w=rod_mass(line,radii,cfg["petiole_density_kg_m3"])
    masses,cloud=[w],[pts]
    for j,start in enumerate(arrays[key+"blades"]):
        grid=p[start:start+396].reshape(44,9,3)
        sample=grid[[0,8,17,25,35,43]][:,[0,4,8]].reshape(-1,3)
        hulls.append(convex(base+"/Blade"+str(j),np.vstack([sample,sample-[0,0,cfg["blade_thickness_m"]]])))
        a,b,c,d=grid[:-1,:-1],grid[1:,:-1],grid[1:,1:],grid[:-1,1:]
        for ta,tb,tc in [(a,b,c),(a,c,d)]:
            areas=np.linalg.norm(np.cross(tb-ta,tc-ta),axis=2)/2
            masses.append(areas.ravel()*cfg["blade_thickness_m"]*cfg["blade_density_kg_m3"])
            cloud.append(((ta+tb+tc)/3).reshape(-1,3))
    for j,(a,b) in enumerate([(0,8),(8,16),(16,23)]):
        capsule(base+"/Rachis"+str(j),line[a],line[b],radii[a])
        hulls.append(np.vstack([line[[a,b]]-radii[a],line[[a,b]]+radii[a]]))
    m,c,I=particle_properties(np.vstack(cloud),np.concatenate(masses))
    return hulls,m,c,I,(line,radii)
def add_mass(prim,m,c,I):
    eig,rot=np.linalg.eigh(I)
    if np.linalg.det(rot)<0: rot[:,0]*=-1
    q=Rotation.from_matrix(rot).as_quat()
    mass=P.MassAPI.Apply(prim)
    mass.CreateMassAttr(float(m))
    mass.CreateCenterOfMassAttr(vec(c))
    mass.CreateDiagonalInertiaAttr(vec(np.maximum(eig,1e-12)))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]),vec(q[:3])))
def bounds(key,p):
    boxes.append((key,p.min(0),p.max(0)))
def joint(name,child,anchor,parent=None,k=None,damp=None,breaking=None,bend_limit=None):
    loc="/Context/Joints/"+name
    joint_schema=P.FixedJoint if k is None else P.Joint
    j=joint_schema.Define(stage,loc)
    j.CreateBody0Rel().SetTargets([path(parent) if parent else support.GetPath()])
    p0=np.array(organs[parent]["center"]) if parent else np.zeros(3)
    j.CreateLocalPos0Attr(vec(anchor-p0))
    j.CreateBody1Rel().SetTargets([path(child)])
    j.CreateLocalPos1Attr(vec(anchor-np.asarray(organs[child]["center"])))
    j.CreateCollisionEnabledAttr(False)
    if k is not None:
        for axis in ("transX","transY","transZ"):
            limit=P.LimitAPI.Apply(j.GetPrim(),axis)
            limit.CreateLowAttr(1); limit.CreateHighAttr(-1)
        for axis in ("rotX","rotY","rotZ"):
            if bend_limit:
                limit=P.LimitAPI.Apply(j.GetPrim(),axis)
                limit.CreateLowAttr(-bend_limit);limit.CreateHighAttr(bend_limit)
            drive=P.DriveAPI.Apply(j.GetPrim(),axis)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(float(k*np.pi/180))
            drive.CreateDampingAttr(float(damp*np.pi/180))
    if breaking:
        j.CreateBreakForceAttr(float(breaking[0]))
        # PhysX angular constraint impulses include the rigid actor lever arms.
        # Material bending failure is evaluated at the abscission section from curvature.
        j.GetPrim().CreateAttribute("crop:breakMomentNm",Sdf.ValueTypeNames.Float).Set(float(breaking[1]))
for key,o in organs.items():
    typ=o["kind"]
    pth=path(key)
    prim=stage.OverridePrim(pth)
    P.RigidBodyAPI.Apply(prim)
    if typ=="Truss":
        P.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
    if typ in ("Truss","Fruit","Pedicel"):
        prim.AddAppliedSchema("PhysxContactReportAPI")
        attr(prim,"physxContactReport:threshold",Sdf.ValueTypeNames.Float,0.)
    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    for kind in ["position","velocity"]:
        attr(prim,"physxRigidBody:solver"+kind.title()+"IterationCount",Sdf.ValueTypeNames.Int,cfg["solver_"+kind+"_iterations"])
    center=np.array(o["center"])
    if typ in ("Fruit","Leaf"):
        tpl=o["template"]
        if tpl not in models: models[tpl]=prototype(tpl,typ)
        hulls,m,c,I,spine=models[tpl]
        A=np.asarray(o["matrix"])
        scale=float(np.cbrt(np.linalg.det(A)))
        R=A/scale
        assert np.allclose(R.T@R,np.eye(3),atol=2e-5)
        density=cfg["fruit_density_kg_m3"][o["maturity"]] if typ=="Fruit" else 1
        mass=m*scale**3*density
        com=A@c
        inertia=(R@I@R.T)*(density*scale**5)
        if typ=="Fruit":
            ped=organs["P_"+key[2:]]
            pts,w=rod_mass(np.array(ped["line"])[4:]-center,np.array(ped["radii"])[4:],cfg["young_shoot_density_kg_m3"])
            composite=np.vstack([com,pts])
            mass,com,parallel=particle_properties(composite,np.r_[mass,w])
            inertia+=parallel
        instance=UsdGeom.Xform.Define(stage,pth+"/Contacts")
        instance.GetPrim().GetInherits().AddInherit("/Context/ShapeLibrary/"+tpl)
        transform=np.eye(4); transform[:3,:3]=A.T
        instance.AddTransformOp().Set(Gf.Matrix4d(transform.tolist()))
        for hull in hulls: bounds(key,hull@A.T+center)
        if typ=="Leaf":
            line,radii=spine
            length=np.linalg.norm(np.diff(line,axis=0),axis=1).sum()*scale
            radius=float(radii[0]*scale)
            # Equivalent cantilever tip stiffness mapped to root rotation.
            k=3*cfg["petiole_E_Pa"]*np.pi*radius**4/(4*length)
            tip=(A@line[-1]+center).tolist()
    else:
        line=np.asarray(o["line"]);radii=np.asarray(o["radii"])
        rod=line[:5] if typ=="Pedicel" else line
        rs=radii[:len(rod)]
        pts,w=rod_mass(rod-center,rs,cfg["young_shoot_density_kg_m3"])
        if typ=="Truss":
            stocks=[pts]; weights=[w]
            for fork in map(np.asarray,o["forks"]):
                fp,fw=rod_mass(fork-center,np.linspace(.00255,.0019,len(fork)),cfg["young_shoot_density_kg_m3"])
                stocks.extend([fp,(fork[-1]-center)[None,:]])
                weights.extend([fw,[4*np.pi/3*.00335*.00310*.00340*cfg["young_shoot_density_kg_m3"]]])
            pts,w=np.vstack(stocks),np.concatenate(weights)
        mass,com,inertia=particle_properties(pts,w)
        inertia+=np.eye(3)*mass*float(np.mean(rs))**2/4
        for j in range(0,len(rod)-1,4):
            end=min(j+4,len(rod)-1)
            capsule(pth+"/Rod"+str(j),rod[j]-center,rod[end]-center,rs[j])
            bounds(key,np.vstack([rod[[j,end]]-rs[j],rod[[j,end]]+rs[j]]))
        if typ=="Truss":
            for fork_i,fork in enumerate(o["forks"]):
                fork=np.array(fork)
                for j,(i,end) in enumerate([(0,3),(3,7)]):
                    radius=.00255 if j==0 else .00195
                    capsule(pth+f"/Fork{fork_i}_{j}",fork[i]-center,fork[end]-center,radius)
                    bounds(key,np.vstack([fork[[i,end]]-radius,fork[[i,end]]+radius]))
        if typ in ("Branch","Truss"):
            length=np.linalg.norm(np.diff(line,axis=0),axis=1).sum()
            k=3*cfg["shoot_E_Pa"]*np.pi*radii[0]**4/(4*length)
            if typ=="Truss":
                collar_length=cfg["truss_collar_diameters"]*2*radii[0]
                k=cfg["shoot_E_Pa"]*np.pi*radii[0]**4/(4*collar_length)
            tip=line[-1].tolist()
    add_mass(prim,mass,com,inertia)
    values[key]={"mass_kg":mass,"com_local_m":com.tolist(),"yaw_inertia_at_com_kg_m2":float(inertia[2,2])}
    if typ in ("Leaf","Branch","Truss"):
        # Effective inertia for the truss spring includes its attached fruit.
        effective_I=np.trace(inertia)/2+mass*float(com@com)
        damp=2*cfg["damping_ratio"].get(typ,.25)*np.sqrt(k*effective_I)
        if typ!="Truss":
            joint("Flex_"+key,key,center,o.get("parent"),k,damp)
        else:
            prim.CreateAttribute("crop:lateralStiffnessNmPerRad",Sdf.ValueTypeNames.Float).Set(float(k))
            prim.CreateAttribute("crop:lateralLimitDegrees",Sdf.ValueTypeNames.Float).Set(cfg["truss_lateral_limit_deg"])
        values[key].update(stiffness_Nm_rad=k,damping_Nms_rad=damp,tip_m=tip)
for key,o in organs.items():
    if o["kind"]!="Pedicel":continue
    fruit="F_"+key[2:]
    line=np.asarray(o["line"]); radii=np.asarray(o["radii"])
    length=np.linalg.norm(np.diff(line,axis=0),axis=1).sum()
    diam=cfg["abscission_diameter_unscaled_m"]*radii[0]/cfg["source_distal_tip_radius_m"]
    # Represent the short compliant abscission neck by one angular spring.
    # Its effective bending length is one knuckle radius, limited by stalk length.
    flex_length=min(length,diam*cfg["flex_zone_diameters"])
    k=cfg["pedicel_E_Pa"]*(np.pi*diam**4/64)/flex_length
    lever=np.linalg.norm(np.asarray(organs[fruit]["center"])-line[0])
    damp=2*cfg["damping_ratio"]["Pedicel"]*np.sqrt(k*values[fruit]["mass_kg"]*lever**2)
    force=cfg["abscission_tensile_strength_Pa"]*np.pi*diam**2/4
    torque=cfg["abscission_bending_strength_Pa"]*np.pi*diam**3/32
    # The fruit bears the full harvest load at the abscission node. The light
    # distal rod follows the fruit and is outside the load-bearing constraint chain.
    joint("Distal_"+key[2:],key,line[4],parent=fruit)
    joint("AZ_"+key[2:],o["parent"],line[0],parent=fruit,k=k,damp=damp,
          breaking=(force,torque),bend_limit=cfg["pedicel_rotation_limit_deg"])
    loc=path(fruit)+"/DistalContact"
    capsule(loc,line[4]-np.asarray(organs[fruit]["center"]),line[-1]-np.asarray(organs[fruit]["center"]),radii[-1])
    bounds(fruit,np.vstack([line[[4,-1]]-radii[-1],line[[4,-1]]+radii[-1]]))
    values[key].update(stiffness_Nm_rad=k,damping_Nms_rad=damp,break_force_N=force,break_torque_Nm=torque,length_m=length,flex_length_m=flex_length)
# The authored greenhouse shows fruit and foliage already carrying their weight.
# Set drive rest angles from the dead-load moments at this observed pose.
for key,o in organs.items():
    typ=o["kind"]
    if typ not in ("Leaf","Branch","Pedicel"):continue
    if typ=="Pedicel":
        loads=["F_"+key[2:]]
        name="AZ_"+key[2:]
    else:
        name="Flex_"+key
        loads=[key]
        if typ=="Branch":loads.extend(k for k,x in organs.items() if x.get("parent")==key)
    anchor=np.array(o["az"] if typ=="Pedicel" else o["center"])
    restoring=np.zeros(3)
    for child in loads:
        arm=np.array(organs[child]["center"])+values[child]["com_local_m"]-anchor
        restoring-=np.cross(arm,[0.,0.,-9.81*values[child]["mass_kg"]])
    target=np.rad2deg(restoring/values[key]["stiffness_Nm_rad"])*(-1 if typ=="Pedicel" else 1)
    prim=stage.GetPrimAtPath("/Context/Joints/"+name)
    for axis,angle in zip(("rotX","rotY","rotZ"),target):
        P.DriveAPI.Get(prim,axis).CreateTargetPositionAttr(float(angle))
    values[key]["dead_load_target_deg"]=target.tolist()
    if typ=="Pedicel":
        from stem_response import configure_joint
        configure_joint(prim, np.subtract(o["line"][1],o["line"][0]), target)
truss_moments={k:values[k]["yaw_inertia_at_com_kg_m2"]+values[k]["mass_kg"]*np.sum(np.asarray(values[k]["com_local_m"])[:2]**2)
              for k,o in organs.items() if o["kind"]=="Truss"}
for k,o in organs.items():
    if o["kind"] not in ("Fruit","Pedicel"):continue
    parent=organs["P_"+k[2:]]["parent"]
    arm=np.array(o["center"])+values[k]["com_local_m"]-np.array(organs[parent]["center"])
    truss_moments[parent]+=values[k]["yaw_inertia_at_com_kg_m2"]+values[k]["mass_kg"]*(arm[:2]@arm[:2])
for k,inertia_z in truss_moments.items():
    values[k]["loaded_yaw_inertia_kg_m2"]=inertia_z
    values[k]["damping_Nms_rad"]=2*cfg["damping_ratio"]["Truss"]*np.sqrt(values[k]["stiffness_Nm_rad"]*inertia_z)
print("Native bodies and joints authored",flush=True)
# Filter only pairs whose collision-proxy boxes overlap in the authored pose.
# This preserves contacts with approaching tools and other, initially separated bodies.
lo=np.asarray([b[1] for b in boxes]);hi=np.asarray([b[2] for b in boxes])
names=np.array([b[0] for b in boxes])
cent=(lo+hi)/2
rad=np.linalg.norm(hi-lo,axis=1)/2
tree=cKDTree(cent)
pairs=set()
for i,near in enumerate(tree.query_ball_point(cent,rad+rad.max()+.0008,workers=4)):
    n=np.asarray(near)
    sel=n[(n>i)&(names[n]!=names[i])]
    hits=sel[((hi[i]+.0008>=lo[sel])&(hi[sel]+.0008>=lo[i])).all(axis=1)]
    for j in hits: pairs.add(tuple(sorted([str(names[i]),str(names[j])])))
np.savez_compressed(here/"build/canopy_contact_bounds.npz", keys=names,ranges=np.stack([lo,hi],axis=1),pairs=sorted(pairs))
grouped=defaultdict(list)
for a,b in sorted(pairs): grouped[a].append(path(b))
for a,others in grouped.items():
    P.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path(a))).CreateFilteredPairsRel().SetTargets(others)
for n,(p,r) in enumerate(json.loads((here/"build/canopy_leaders.json").read_text())):
    line=np.asarray(p)
    plants=sorted({o["plant"] for o in organs.values()})
    leader_path=f"/Context/LeaderContacts/S{n}"
    leader=UsdGeom.Xform.Define(stage,leader_path)
    P.RigidBodyAPI.Apply(leader.GetPrim()).CreateKinematicEnabledAttr(True)
    P.FilteredPairsAPI.Apply(leader.GetPrim()).CreateFilteredPairsRel().SetTargets(
        [path(k) for k,o in organs.items() if o["plant"]==plants[n] and o["kind"] in ("Branch","Leaf","Truss")])
    for i in range(0,82,8):
        capsule(leader_path+f"/Part{i}",line[i],line[min(i+8,82)],r[i])
stage.GetRootLayer().Save()
(here/"build/canopy_physics_values.json").write_text(json.dumps(values,separators=(",",":")))
print(dict(Counter(o["kind"] for o in organs.values())),len(pairs),"rest-box filtered pairs",flush=True)
