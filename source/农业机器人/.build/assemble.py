from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
import base,plant,botany as bot,cultivation as cu,structure as st
from base import *
init();S=bpy.context.scene
bot.plant_materials();cu.facility_mats()
frame=collection('01 • Greenhouse | 8.84 × 14.50 m')
st.greenhouse(frame);st.ground(collection('02 • Floor'))
rows=[-3.49,-2.15,-.85,.85,2.15,3.49];ys=[-5.60+i*.54 for i in range(22)];root_z=.355
st.beds(rows,ys,root_z,collection('03 • Fertigation and crop supports'))
plants=collection('04 • Crop | six rows')
hero=None
for ix,x in enumerate(rows):
    row=collection(f'R{ix+1:02d} | trained vines',plants)
    for j,y in enumerate(ys):
        sid=18071+ix*1097+j*89;r=random.Random(sid)
        tag=f'R{ix+1:02d}-P{j+1:02d}'
        cc=collection(tag,row)
        ishero=ix==2 and j==3
        if ishero:
            hero=plant.makeplant(317,cc,tag+' | LA-017',hero=True,wire=2.60-root_z,origin=(x,y,root_z));hero.rotation_euler.z=1.13
        else:
            o=plant.makeplant(sid,cc,tag+' | vine',r.uniform(1.67,2.12),bank=True,wire=2.60-root_z,origin=(x+r.uniform(-.017,.017),y+r.uniform(-.038,.038),root_z))
            o.rotation_euler.z=r.uniform(-pi,pi)
    print('Built full row',ix+1,flush=True)
photo=collection('05 • Cameras and daylight')
world(.46,True)
sun=bpy.data.lights.new('Sun | late morning','SUN');sun.energy=2.05;sun.angle=math.radians(10);sun.color=(1.0,.909,.776)
o=obj('Sun | through the east curtain',sun,photo,pos=(-3.9,1.3,6.65));point(o,(0,-.30,0))
area('Sky fill | broad opening',(-2.0,-5.95,3.28),(-.5,-2.6,.98),260,5,(.88,.94,1),photo,'RECTANGLE',4)
area('Diffuse side light',(2.9,-3.0,3.76),(-.66,-3.6,1.04),155,2.6,(1,.96,.85),photo,'RECTANGLE',3.0)
wide=camera('01 | Aisle overview',(.20,-6.92,1.56),(-.15,1.05,1.62),21,photo)
bpy.context.view_layer.update()
def hw(p):return hero.matrix_world@V(p)
macro=camera('03 | Picking workspace',hw((.27,-.80,.64)),hw((.145,-.113,.468)),57,photo,focus=hw((.145,-.131,.462)),stop=8)
S.camera=wide;S.render.resolution_x=2880;S.render.resolution_y=1800;S.render.filepath='//renders/01_Greenhouse.png';S.cycles.samples=80
S['crop_layout']='6 rows, 22 plants per row, nominal 0.54 m in-row. R03-P04 is the picking-camera specimen.'
S['camera_03_subject']='R03-P04 / Truss 01';S['dimensions_m']=[8.84,14.5,4.28]
save(ROOT/'LinkAgent_Tomato_Greenhouse.blend')
render(wide,(1056,660),D/'proofs'/'aisle.png',12)
render(macro,(1008,672),D/'proofs'/'workspace.png',16)

