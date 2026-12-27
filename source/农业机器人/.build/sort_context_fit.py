from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
from bpy_extras.object_utils import world_to_camera_view
s=bpy.data.scenes['01 | Greenhouse'];cam=bpy.data.objects['05 | Harvest and grading'];s.collection.objects.link(cam)
cam.location=(-3.05,-10.65,1.89);point(cam,(-1.31,-7.15,1.09));cam.data.lens=29.5
bpy.context.view_layer.update()
c=bpy.data.collections['TS-01 | Tomato Sorting Workstation']
vs=[world_to_camera_view(s,cam,o.matrix_world@V(p)) for o in c.all_objects if o.type in ('MESH','FONT') for p in o.bound_box]
rx=(min(p.x for p in vs),max(p.x for p in vs));ry=(min(p.y for p in vs),max(p.y for p in vs))
print('FRAMES',rx,ry,'SHIFT',(.043-ry[0])/-1.6)



