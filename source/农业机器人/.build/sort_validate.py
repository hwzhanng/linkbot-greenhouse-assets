import bpy,math,sys
from pathlib import Path
from collections import Counter
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
p=Path(bpy.data.filepath)
studio=bpy.data.scenes['04 | Sorting workstation'];bpy.context.window.scene=studio;bpy.context.view_layer.update()
asset=bpy.data.collections['TS-01 | Tomato Sorting Workstation'];parts=list(asset.all_objects)
root=bpy.data.objects['TS-01 | WORKSTATION'];berries=[o for o in parts if o.get('organ')=='berry']
counts=Counter(o['station_zone'] for o in berries)
assert counts=={'Incoming':19,'Transfer':1,'Inspection':1,'Ripe output':6,'Turning output':4,'Green output':5},counts
assert asset.asset_data and len({o.get('fruit_id') for o in berries})==len(berries)
assert set(parts)=={root,*root.children_recursive}
assert not any(o.instance_type=='COLLECTION' for o in parts)
assert not list(bpy.data.libraries)
assert all(im.packed_file for im in bpy.data.images if im.source=='FILE')
assert len([o for o in parts if o.name.startswith('R06 passive roller')])==8
assert len([o for o in parts if 'removable grade bin' in o.name])==3
target=next(o for o in berries if o['station_zone']=='Inspection');assert target.get('fruit_id')=='TS-F021'
pad=target.parent;target_center=pad.matrix_world.inverted()@target.matrix_world.translation
assert .650/2-abs(target_center.x)>=.24 and .592/2-abs(target_center.y)>=.24
for f in berries:
    if f.get('station_zone')=='Transfer':continue
    own=f.matrix_basis
    h=min((own@v.co).z for v in f.data.vertices)
    assert abs(h-f['support_z_local_m'])<.0001,(f.name,h,f['support_z_local_m'])
# Independently verify registered children move with a bin and the inspection target stays put.
out=bpy.data.objects['G1 removable grade bin | RIPE'];f=next(a for a in berries if a.parent==out)
p0=f.matrix_world.translation.copy();t0=target.matrix_world.translation.copy();before=out.location.copy()
out.location.y+=.1;bpy.context.view_layer.update()
assert abs((f.matrix_world.translation-p0).length-.1)<1e-4 and (target.matrix_world.translation-t0).length<1e-5
out.location=before;bpy.context.view_layer.update()
imgs=[studio]
if len(bpy.data.scenes)>1:
    comb=bpy.data.scenes['05 | Harvest and sorting'];imgs.append(comb)
    assert root.name in comb.objects and root.name in bpy.data.scenes['01 | Greenhouse'].objects
    assert root.name not in bpy.data.scenes['02 | Single vine'].objects
    assert len([o for o in comb.objects if o.get('architecture_seed') is not None])==132
    assert set(bpy.data.scenes.keys())=={'01 | Greenhouse','02 | Single vine','03 | Picking workspace','04 | Sorting workstation','05 | Harvest and sorting'}
    assert abs(comb.objects['End-wall film | -1'].location.y+3.625)<.001
for sc in imgs:
    bpy.context.window.scene=sc;bpy.context.view_layer.update();cam=sc.camera
    pts=[world_to_camera_view(sc,cam,o.matrix_world@Vector(v)) for o in parts if o.type in ('MESH','FONT') for v in o.bound_box]
    bounds=[min(v.x for v in pts),max(v.x for v in pts),min(v.y for v in pts),max(v.y for v in pts)]
    assert min(bounds[0],bounds[2])>=.01 and max(bounds[1],bounds[3])<=.995,bounds
    print('FRAMING',sc.name,[round(a,3) for a in bounds],sc.render.resolution_x,sc.render.resolution_y)
print('VALIDATED',p.name,'OBJECTS',len(parts),'FRUIT',len(berries),dict(counts),'INDEPENDENT ROOTS',root.name)


