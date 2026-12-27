from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
from polish import *
setup_gpu();house_light();wide=S.camera;wide_pose(wide)
for c in S.collection.children:
    if c.name.startswith(('03 •','04 •')):c.hide_render=True
render(wide,(640,400),D/'proofs'/'shell.png',12)
film=next(c for c in bpy.data.collections if c.name.startswith('Cladding |'));film.hide_render=True
render(wide,(640,400),D/'proofs'/'naked.png',8)

