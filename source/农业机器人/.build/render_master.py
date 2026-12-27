from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import setup_gpu
setup_gpu()
for name in ['03 | Picking workspace','01 | Greenhouse']:
    s=bpy.data.scenes[name];bpy.context.window.scene=s;s.cycles.device='GPU'
    assert s.render.resolution_percentage==100 and s.camera
    print('Rendering',s.name,list((s.render.resolution_x,s.render.resolution_y)),bpy.path.abspath(s.render.filepath),flush=True)
    bpy.ops.render.render(write_still=True,scene=s.name)

