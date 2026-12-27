from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
from polish import *
setup_gpu();finish_surfaces();house_light();S.render.use_persistent_data=True
cam=bpy.data.objects['03 | Picking workspace'];wide=bpy.data.objects['01 | Aisle overview']
wide_pose(wide);render(wide,(1008,630),D/'proofs'/'elevated.png',12)
for k,src,aim,focus,lens,stop in [
('alpha',(-.26,-.83,.49),(.12,-.12,.48),(.122,-.154,.451),55,7.1),
('beta',(.65,-.60,.54),(.14,-.12,.475),(.16,-.14,.46),60,7.1),
('gamma',(-.49,-.76,.51),(-.074,-.144,.729),(-.106,-.145,.713),59,6.3)
]:
    cam_pose(cam,src,aim,focus,lens,stop);render(cam,(900,600),D/'proofs'/(k+'.png'),18)

