from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import setup_gpu
setup_gpu();s=bpy.context.scene;bpy.context.preferences.filepaths.save_version=0
c=bpy.data.collections['TS-01 | Tomato Sorting Workstation']
with bpy.context.temp_override(id=c):
    bpy.ops.ed.lib_id_load_custom_preview(filepath=str(D/'proofs'/'sort-studio.png'))
bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath,compress=True)
print('STUDIO',s.render.resolution_x,s.render.resolution_y,s.render.filepath,flush=True)
bpy.ops.render.render(write_still=True,scene=s.name)

