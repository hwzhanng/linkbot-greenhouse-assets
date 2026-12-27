"""Flatten moving organ visuals into metric rigid-body frames, retaining the authored meshes."""
import json
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
source = HERE.parent / "农业机器人/LinkAgent_Tomato_Greenhouse.blend"
bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
scene = bpy.data.scenes["01 | Greenhouse"]
bpy.context.window.scene = scene
bpy.context.view_layer.update()
objects = list(scene.objects)
plants = sorted((o for o in objects if "architecture_seed" in o), key=lambda o:o.name)
station = scene.objects["TS-01 | WORKSTATION"]
bpy.data.batch_remove([station, *station.children_recursive])
records, arrays, templates = {}, {}, {}
stem_axes = []
world = {}
def xyz(o):
    return np.array(world[o])[:3,3]
def points(mesh):
    a = np.empty((len(mesh.vertices),3),np.float32)
    mesh.vertices.foreach_get("co",a.ravel())
    return a
def empty(name, parent=None, center=None):
    o=bpy.data.objects.new(name,None)
    scene.collection.objects.link(o)
    o.parent=parent
    if center is not None: o.location=center
    return o
groups={k:empty("Sim"+k) for k in ("Fruit","Pedicel","Leaf","Branch","Truss")}
def wrapper(kind, key, center):
    return empty(key,groups[kind],center)
def attach(o, holder, center):
    o.parent=holder
    o.matrix_parent_inverse=Matrix.Identity(4)
    o.matrix_basis=Matrix.Translation(-Vector(center)) @ world[o]
def template(o, kind):
    name=o.data.name
    if name in templates: return templates[name]
    key="M"+str(len(templates))
    templates[name]=key
    m=o.data
    p=points(m)
    arrays[key+"p"]=p
    m.calc_loop_triangles()
    t=np.empty((len(m.loop_triangles),3),np.int32)
    m.loop_triangles.foreach_get("vertices",t.ravel())
    s=np.empty(len(t),np.int32)
    m.loop_triangles.foreach_get("material_index",s)
    arrays[key+"t"]=t[s==0] if kind=="Fruit" else t
    if kind=="Leaf":
        # Each authored blade has two 44x9 surfaces and an edge strip.
        starts=[]
        for poly in m.polygons:
            if poly.material_index < 4:
                start=poly.vertices[0]
                if not starts or start >= starts[-1]+792:
                    starts.append(start)
        assert starts and max(starts)+792<=len(p),(name,starts)
        arrays[key+"blades"]=np.array(starts,np.int32)
    return key
def segment_visual(name,p,material,holder,center):
    # Rings remain in their original world locations with a shared cut plane.
    faces=[(i*8+j,i*8+(j+1)%8,(i+1)*8+(j+1)%8,(i+1)*8+j)
           for i in range(len(p)-1) for j in range(8)]
    faces.extend([tuple(reversed(range(8))),tuple(range(p.size//3-8,p.size//3))])
    m=bpy.data.meshes.new(name)
    m.from_pydata((p.reshape(-1,3)-center).tolist(),[],faces)
    m.materials.append(material)
    o=bpy.data.objects.new(name,m)
    scene.collection.objects.link(o)
    o.parent=holder
    for face in m.polygons: face.use_smooth=True
def transform(o,p):
    m=np.asarray(world[o])
    return p@m[:3,:3].T+m[:3,3]
for plant in plants:
    children=list(plant.children_recursive)
    world.update({o:o.matrix_world.copy() for o in children})
    pid=plant.name.split(" |")[0]
    fruits=sorted((o for o in children if o.get("organ")=="berry"),key=lambda o:o["organ_id"])
    branch_keys=[]
    for i,o in enumerate(sorted((o for o in children if o.name.startswith("Axillary side shoot")),key=lambda o:o.name)):
        rings=transform(o,points(o.data)).reshape(9,8,3)
        line=rings.mean(axis=1)
        key="B_"+pid.replace("-","_")+"_"+str(i)
        root=line[0]
        holder=wrapper("Branch",key,root)
        attach(o,holder,root)
        records[key]=dict(kind="Branch",plant=pid,center=root.tolist(),line=line.tolist(),
                          radii=np.linalg.norm(rings-line[:,None],axis=2).mean(axis=1).tolist())
        branch_keys.append(key)
    for i,o in enumerate(sorted((o for o in children if o.name.startswith(("Compound leaf","Axillary young leaf"))),key=lambda o:o.name)):
        key="L_"+pid.replace("-","_")+"_"+str(i)
        root=xyz(o)
        parent=None
        if o.name.startswith("Axillary young leaf"):
            parent=min(branch_keys,key=lambda k:np.linalg.norm(np.asarray(records[k]["line"])-root,axis=1).min())
        holder=wrapper("Leaf",key,root)
        records[key]=dict(kind="Leaf",plant=pid,center=root.tolist(),parent=parent,
                          matrix=np.array(world[o])[:3,:3].tolist(),template=template(o,"Leaf"))
        attach(o,holder,root)
    truss_keys={}
    for truss in sorted({o.parent for o in fruits},key=lambda o:o.name):
        group=sorted((o for o in fruits if o.parent==truss),key=lambda o:o["organ_id"])
        prefix=group[0]["organ_id"].split(".")[0].replace("-","_").replace("/","_")
        key="T_"+prefix
        mesh=next(o for o in truss.children if o.name.startswith("Peduncle |"))
        p=transform(mesh,points(mesh.data))
        count=8+3*len(group)-1
        rings=p[:count*9].reshape(count,9,3)
        line=rings.mean(axis=1)
        offset=count*9+85*6
        forks=[]
        for fruit in group:
            seg=p[offset:offset+56].reshape(8,7,3).mean(1)
            az=np.asarray(world[truss] @ Vector(fruit["pick_joint_truss_m"]))
            assert np.linalg.norm(seg[-1]-az)<.00001,(key,offset,seg[-1],az)
            forks.append(seg.tolist())
            offset+=56+47
        root=line[0]
        holder=wrapper("Truss",key,root)
        attach(mesh,holder,root)
        truss_keys[truss]=key
        records[key]=dict(kind="Truss",plant=pid,center=root.tolist(),line=line.tolist(),forks=forks,
                          radii=np.linalg.norm(rings-line[:,None],axis=2).mean(axis=1).tolist())
    for o in fruits:
        fid=o["organ_id"]
        suffix=fid.replace("-","_").replace("/","_").replace(".","_")
        key="F_"+suffix
        center=xyz(o)
        children_f=list(o.children)
        ped=next(c for c in children_f if c.name.startswith("Pedicel |"))
        rings=transform(ped,points(ped.data)).reshape(8,8,3)
        line=rings.mean(axis=1)
        az=np.array(world[o.parent] @ Vector(o["pick_joint_truss_m"]))
        assert np.linalg.norm(line[0]-az)<.00001
        mid=line[4]
        holder=wrapper("Fruit",key,center)
        records[key]=dict(kind="Fruit",id=fid,plant=pid,maturity=o.get("maturity"),
                          center=center.tolist(),matrix=np.array(world[o])[:3,:3].tolist(),template=template(o,"Fruit"))
        rod="P_"+suffix
        ph=wrapper("Pedicel",rod,mid)
        records[rod]=dict(kind="Pedicel",id=fid,plant=pid,center=mid.tolist(),line=line.tolist(),
                          radii=np.linalg.norm(rings-line[:,None],axis=2).mean(axis=1).tolist(),
                          az=az.tolist(),parent=truss_keys[o.parent])
        material=ped.data.materials[0]
        segment_visual("AZ side "+suffix,rings[:5],material,ph,mid)
        segment_visual("Fruit side "+suffix,rings[4:],material,holder,center)
        attach(o,holder,center)
        bpy.data.objects.remove(ped,do_unlink=True)
    # Use the centerlines of the twine-supported leaders for fixed collision.
    leader=next(o for o in plant.children if o.name.startswith("Leader |"))
    rings=transform(leader,points(leader.data)[:83*14]).reshape(83,14,3)
    line=rings.mean(axis=1)
    stem_axes.append([line.tolist(),np.linalg.norm(rings-line[:,None],axis=2).mean(axis=1).tolist()])
(HERE/"build/canopy_organs.json").write_text(json.dumps(records,separators=(",",":")))
(HERE/"build/canopy_leaders.json").write_text(json.dumps(stem_axes,separators=(",",":")))
np.savez_compressed(HERE/"build/canopy_templates.npz",**arrays)
print("Exporting",len(records),"organs",len(templates),"templates",flush=True)
bpy.context.view_layer.update()
bpy.ops.wm.usd_export(filepath=str(HERE/"scenes/greenhouse_botanical.usdc"),root_prim_path="/Context",
                      use_instancing=True,export_materials=True,export_custom_properties=True,
                      convert_world_material=False,export_animation=False,export_hair=False)
