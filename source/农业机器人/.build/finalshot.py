from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
setup_gpu()
S=bpy.context.scene
k=sys.argv[sys.argv.index('--')+1] if '--' in sys.argv else 'single'
if k=='single':
    render(S.camera,(1600,2160),ROOT/'renders'/'02_Specimen.png',110)
elif k=='wide':
    render(bpy.data.objects['01 | Aisle overview'],(2880,1800),ROOT/'renders'/'01_Greenhouse.png',80)
elif k=='pick':
    render(bpy.data.objects['03 | Picking workspace'],(2560,1704),ROOT/'renders'/'03_Picking_Workspace.png',112)

