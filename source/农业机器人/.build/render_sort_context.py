from pathlib import Path
import bpy,sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import setup_gpu
s=bpy.data.scenes['05 | Harvest and sorting'];bpy.context.window.scene=s;setup_gpu()
assert s.render.resolution_x==2880 and s.render.resolution_y==1800
print('FINAL',s.name,s.cycles.samples,bpy.path.abspath(s.render.filepath),flush=True)
bpy.ops.render.render(write_still=True,scene=s.name)

