import bpy
from mathutils import Vector
s=bpy.data.scenes['01 | Greenhouse']
for c in s.collection.children:print('ROOT',c.name,len(c.objects))
c=next(c for c in s.collection.children if c.name.startswith('01 •'))
for o in c.all_objects:
    if any(w in o.name for w in ['End frame','End-wall','Roof membrane','Portal','End mullion','Side curtain','Purlins','extract','Base shoe','Roof hems']):
        pts=[o.matrix_world@Vector(p) for p in o.bound_box];print(o.name,[(round(min(p[i] for p in pts),2),round(max(p[i] for p in pts),2)) for i in range(3)])

