from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from sort_station import *
from sort_fruit import HarvestLot
from finishing import material_layout
init();S=bpy.context.scene;S.name='04 | Sorting workstation'
m=matlib()
asset=collection('TS-01 | Tomato Sorting Workstation');asset.asset_mark()
asset.asset_data.description='Metric postharvest station: receiving tray, manual rollers, inspection pad, three removable grades and individual fruit.'
for tag in ['postharvest','tomato','sorting','LinkAgent']:asset.asset_data.tags.new(tag)
root=obj('TS-01 | WORKSTATION',None,asset);root['deck_height_m']=DECK;root['deck_width_m']=2.12;root['deck_depth_m']=.87
def sub(name):
    cc=collection(name,asset);return cc,obj(name+' assembly',None,cc,root)
ch,ph=sub('TS-A | Chassis and deck');frame(ch,ph,m)
cr,pr=sub('TS-B | Receiving and transfer');pan,liner=receiving(cr,pr,m)
ci,pi0=sub('TS-C | Inspection');pad=inspection(ci,pi0,m)
cg,pg=sub('TS-D | Grade outlets');bins=outlets(cg,pg,m)
cl,pl=sub('TS-E | Inspection luminaire');task_light(cl,pl,m)
cf=collection('TS-F | Individual harvested tomatoes',asset)
lot=HarvestLot()
st=['Red','Pink','Mature green','Turning','Deep red','Mature green','Breaker','Red','Turning','Pink','Deep red','Immature','Red','Breaker','Pink','Red','Turning','Mature green','Red']
lot.group(st,(.404,.650),.0055,cf,liner,'Incoming')
f=lot.select('Turning')
r,hh=lot.transformed(f);lot.set(f,(-.418,-.023),DECK+.011-.00078*4+.016-.001,cf,pr,'Transfer')
source=lot.forms['Red'];targetform=(source,(.0465,.047,.048),Euler((-.38,.32,-.70)),True)
one=lot.set(targetform,(.018,-.043),.009,cf,pad,'Inspection');one['role']='individual inspection target';root['target_fruit_id']=one['fruit_id']
for j,stage in enumerate([['Red','Deep red','Red','Red','Red','Deep red'],['Turning','Pink','Breaker','Turning'],['Mature green','Mature green','Mature green','Immature','Mature green']]):
    lot.group(stage,(.525,.181),.006,cf,bins[j],['Ripe output','Turning output','Green output'][j])
lot.cleanup()
studio=collection('TS photography | Studio and cameras')
rig=obj('TS photo rig | scene origin',None,studio)
floor=organic('TS studio | pale mineral floor',(.070,.082,.073),(.085,.097,.084),6,.83,.00026)
g=Geo();profile=[(-15,0),(2.7,0)]+[(2.7+.95*sin(i*pi/2/24),.95*(1-cos(i*pi/2/24))) for i in range(1,25)]+[(3.65,8)]
rows=[]
for y,z in profile:rows.append([g.pt((x,y,z-.0006)) for x in [-16,16]])
for a,b in zip(rows,rows[1:]):g.face((a[0],a[1],b[1],b[0]))
obj('TS studio | mineral sweep',g.mesh('Seamless mineral sweep',[floor],True),studio,rig)
world(.115,True)
def soft(n,pos,aim,w,size,color,height):
    o=area(n,pos,aim,w,size,color,studio,'RECTANGLE',height);o.parent=rig
soft('TS studio | packing shed window',(-2.2,-1.65,3.6),(0,0,.85),225,1.65,(1,.927,.81),2.5)
soft('TS studio | white bounce',(1.95,-1.2,2.25),(0,0,.83),45,1.35,(.85,.92,1),2.0)
soft('TS studio | rear strip',(.2,1.7,2.8),(0,0,.85),155,2.35,(1,.96,.87),.71)
cam=camera('04 | Workstation portrait',(1.26,-3.63,2.73),(-.03,0,.78),54.5,studio,focus=(0,0,.85),stop=13);cam.parent=rig;cam.data.shift_y=-.031
S.camera=cam;S.view_settings.look='AgX - Medium High Contrast';S.view_settings.exposure=-.24
S.render.resolution_x=3000;S.render.resolution_y=2250;S.cycles.samples=104;S.render.filepath='//../renders/04_Sorting_Workstation.png'
material_layout()
note=bpy.data.texts.new('TS-01 | 资产使用说明')
note.write('TS-01 番茄分拣工作台\n台面 2.12 × 0.87 m，高 0.925 m。操作面为铭牌所在的一侧。左侧收果，经无动力滚筒送到中央软垫。右侧三个可拆洗浅筐分别收纳红熟、转色和绿果。\n单果检查目标为 '+one['fruit_id']+'。在 Outliner 中选择 TS-01 | WORKSTATION 可整体移动，选择任一托盘会带走其中的果实。单个果实支持独立选取、旋转与移动。台面、支架、滚筒、灯具及紧固件也可分别编辑。\n设计参考 NC State Extension 的人工分拣台高度、可及范围和照明建议。\nhttps://content.ces.ncsu.edu/introduction-to-the-postharvest-engineering-for-fresh-fruits-and-vegetables/8-harvesting-and-handling-fresh-produce\n')
save(ROOT/'assets'/'Tomato_Sorting_Workstation.blend')
render(cam,(1080,810),D/'proofs'/'sort-studio.png',22)


