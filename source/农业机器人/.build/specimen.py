from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
import base
from base import *
import plant,botany as bot,cultivation as cu
init();S=bpy.context.scene;bot.plant_materials();cu.facility_mats()
spec=collection('01 • Solanum lycopersicum | LA-017')
rr=plant.makeplant(317,spec,'LA-017 | complete specimen',hero=True,wire=2.03,origin=(0,0,.136))
spec.asset_mark();spec.asset_data.description='Complete fruiting high-wire tomato, metric. Each berry carries its calyx and distal pedicel.'
ctx=collection('02 • Root zone and training')
for n,me in zip(['Split sleeve','Coir slab','Husk and fibres'],cu.slab(634,.40,.26)):obj(n,me,ctx,pos=(0,0,.136))
obj('Drip stake and feeder',cu.dripper(7),ctx,pos=(0,0,.136))
gg=Geo();gg.tube([(.13,-.19,.107),(.13,.19,.107)],.008,12);obj('Irrigation lateral',gg.mesh('PE lateral',[cu.PIPE]),ctx)
gg=Geo();gg.tube([(-1.3,0,2.166),(1.3,0,2.166)],.0016,8);obj('Training wire',gg.mesh('Tension wire',[cu.STEEL]),ctx)
studio=collection('03 • Specimen photography')
mat=organic('Backdrop | olive-grey mineral plaster',(.016,.027,.020),(.032,.045,.034),.68,.91,.0011)
# Seamless photographic sweep, two metres behind the specimen.
g=Geo();curve=[(-25,0),(1.05,0)]+[(1.05+.9*sin(i*pi/2/16),.9*(1-cos(i*pi/2/16))) for i in range(1,17)]+[(1.95,9)]
prev=None
for y,z in curve:
    new=[g.pt((x,y,z-.004)) for x in [-22,22]]
    if prev:g.face((prev[0],prev[1],new[1],new[0]))
    prev=new
obj('Sweep | continuous backdrop',g.mesh('Cyclorama',[mat]),studio)
world(.12)
area('Daylight | broad left window',(-2.3,-2.0,3.3),(0,0,1.10),285,1.25,(1,.92,.81),studio,'RECTANGLE',2.7)
area('Bounce | frontal muslin',(1.6,-2.0,2.05),(0,0,1.14),65,2.35,(.83,.91,1),studio)
area('Edge | rear overhead',(.6,1.1,3.3),(0,0,1.22),235,1.5,(1,.94,.80),studio,'RECTANGLE',2.5)
cam=camera('02 | Individual vine • 72 mm',(.67,-4.0,1.27),(0,0,1.068),60.0,studio,focus=(0,0,1.08),stop=13)
close=camera('Proof | berry skin and leaf venation',(.31,-.87,1.03),(.119,-.107,.630),75,studio,focus=(.15,-.15,.56),stop=10)
S.camera=cam;S.render.resolution_x=1600;S.render.resolution_y=2160;S.render.filepath='//../renders/02_Specimen.png';S.cycles.samples=96
save(ROOT/'assets'/'LA-017_Tomato_Plant.blend')
render(cam,(770,1040),D/'proofs'/'single.png',16)
render(close,(850,670),D/'proofs'/'fruit.png',22)

