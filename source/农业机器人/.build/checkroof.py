from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
setup_gpu()
for c in S.collection.children:
    if c.name.startswith(('03 •','04 •')):c.hide_render=True
for o in S.objects:
    if o.type=='LIGHT' and o.data.type=='AREA':o.hide_render=True
render(S.camera,(724,452),D/'proofs'/'shell-day.png',12)

