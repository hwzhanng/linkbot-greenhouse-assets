from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
bpy.context.preferences.filepaths.save_version=0
crop=next(c for c in S.collection.children if c.name.startswith('04 • Crop'))
for o in S.objects:
    if o.type=='LIGHT' and o.data.type=='AREA':o.light_linking.receiver_collection=crop
# Bring the portrait asset thumbnail into the all-in-one file as well.
c=next(c for c in bpy.data.collections if c.asset_data)
with bpy.context.temp_override(id=c):
    bpy.ops.ed.lib_id_load_custom_preview(filepath=str(D/'proofs'/'single-final.jpg'))
bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath,compress=True)

