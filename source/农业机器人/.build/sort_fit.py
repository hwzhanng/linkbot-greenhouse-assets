import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
s=bpy.context.scene;cam=s.camera;c=bpy.data.collections['TS-01 | Tomato Sorting Workstation']
pts=[]
for o in c.all_objects:
    if o.type not in ('MESH','FONT'):continue
    for v in o.bound_box:
        p=world_to_camera_view(s,cam,o.matrix_world@Vector(v));pts.append((p.x,p.y,o.name))
print('FRAMING',min(pts,key=lambda a:a[0]),max(pts,key=lambda a:a[0]),min(pts,key=lambda a:a[1]),max(pts,key=lambda a:a[1]))

