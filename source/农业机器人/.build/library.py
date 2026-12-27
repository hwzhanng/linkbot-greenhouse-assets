from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
import botany as bot
init();S=bpy.context.scene;bot.plant_materials()
samples=[('01','Immature',.0155,112),('02','Mature green',.030,398),('03','Breaker',.0375,706),('04','Turning',.0405,218),('05','Pink',.042,640),('06','Red',.0465,89),('07','Deep red',.051,1042)]
c=collection('01 • Independently appendable fruit assets')
for j,(n,stage,r,seed) in enumerate(samples):
    cc=collection('LA-F'+n+' | '+stage,c);me,se,top=bot.pomology(seed,stage);bottom=min(v.co.z for v in me.vertices)
    pos=V(((j-3)*.122,0,-bottom*r))
    f=obj('LA-F'+n+' | '+stage,me,cc,pos=pos);f.scale=(r,)*3;f['organ']='berry';f['maturity']=stage
    f['equatorial_diameter_mm']=round(1000*r*(max(v.co.x for v in me.vertices)-min(v.co.x for v in me.vertices)),1)
    obj('LA-F'+n+' | calyx',se,cc,f)
    gg=Geo();p=path((0,0,top),(.013,.019,top+.195),(.14,-.004,top+.31),(.088,.055,top+.405),12)
    gg.tube(p,lin(.060,.034,12),10);gg.ball(p[-1],(.040,.041,.041),0,9,6)
    obj('LA-F'+n+' | distal pedicel',gg.mesh('Picker-side stalk',[bot.CALYX]),cc,f)
    cc.instance_offset=pos;cc.asset_mark();cc.asset_data.description=f'{stage} tomato with calyx and detachable stem segment. Metric scale.'
    for tag in ['tomato','harvest',stage]:cc.asset_data.tags.new(tag)
studio=collection('02 • Catalogue lighting')
mat=material('Catalogue | charcoal',(.045,.055,.045),.86)[0]
box('Sweep',(0,0,-.252),(4,4,.5),mat,studio)
world(.24);area('Diffuse key',(-.46,-.60,.83),(0,0,.05),42,.63,(1,.91,.80),studio,'RECTANGLE',.85)
area('Bounce card',(.42,-.40,.41),(0,0,.05),15,.42,(.80,.91,1),studio)
area('High rim',(.02,.59,.76),(0,0,.05),35,.58,(1,.91,.78),studio)
cam=camera('Catalogue | maturity sequence',(0,-1.39,.55),(0,0,.053),54,studio)
S.camera=cam;S.render.resolution_x=2100;S.render.resolution_y=750;S.cycles.samples=80
save(ROOT/'assets'/'Tomato_Fruit_Library.blend')
render(cam,(1008,360),D/'proofs'/'library.png',16)

