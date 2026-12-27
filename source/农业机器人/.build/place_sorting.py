from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
from sort_bay import annex,FLOOR
s=bpy.data.scenes['01 | Greenhouse'];bpy.context.window.scene=s
setup_gpu();bpy.context.preferences.filepaths.save_version=0
site=annex(s)
with bpy.data.libraries.load(str(ROOT/'assets'/'Tomato_Sorting_Workstation.blend'),link=False) as (a,b):
    b.scenes=['04 | Sorting workstation']
studio=b.scenes[0];studio.render.filepath='//renders/04_Sorting_Workstation.png'
asset=next(c for c in studio.collection.children if c.asset_data);r=bpy.data.objects['TS-01 | WORKSTATION']
loc=V((-1.59,-7.73,FLOOR));r.location=loc
rig=bpy.data.objects['TS photo rig | scene origin'];rig.location=loc
asset.instance_offset=loc
s.collection.children.link(asset)
pick=bpy.data.scenes['03 | Picking workspace']
pick.collection.children.link(asset);pick.collection.children.link(site)
s['cropping_section_m']=[8.84,14.50];s['overall_dimensions_m']=[8.84,18.125,4.28];s['dimensions_m']=[8.84,18.125,4.28]
s['packing_bay_m']=3.625
pick['dimensions_m']=[8.84,18.125,4.28]
combined=s.copy();combined.name='05 | Harvest and sorting'
photo=collection('TS photography | Packhouse views',combined.collection)
cam=camera('05 | Harvest and grading',(-.25,-10.37,1.85),(-1.37,-7.20,1.15),34,photo,focus=(-1.55,-7.69,1.00),stop=11)
alt=camera('TS alternate | Row to bench',(-2.93,-10.46,1.80),(-1.28,-7.14,1.14),34,photo,focus=(-1.53,-7.64,1.05),stop=11)
bounce=area('TS | soft headhouse bounce',(-1.74,-9.68,2.72),(-1.5,-7.69,.96),52,1.45,(1,.94,.86),photo,'RECTANGLE',2.12)
bounce.light_linking.receiver_collection=asset
combined.camera=cam;combined.cycles.samples=88;combined.render.resolution_x=2880;combined.render.resolution_y=1800;combined.render.filepath='//renders/05_Greenhouse_Sorting.png'
combined['aisle_to_station']='Harvest rows → protected header crossing → incoming tray → single-fruit pad → removable maturity bins'
notes=next(t for t in bpy.data.texts if t.name.startswith('项目导览'))
txt=notes.as_string().replace('三个独立构图','五个独立构图').replace('温室 8.84 m × 14.50 m','种植段 8.84 m × 14.50 m')
txt=txt.replace('03 | Picking workspace  果穗工作区 2560 × 1704','03 | Picking workspace  果穗工作区 2560 × 1704\n04 | Sorting workstation  独立分拣台 3000 × 2250\n05 | Harvest and sorting  采摘行与分拣区 2880 × 1800')
notes.clear();notes.write(txt+'\n分拣台 TS-01\n入口端沿原拱架模数续建两跨操作间，总长 18.125 m，脊高 4.28 m。台面离操作间地坪 0.925 m，独立资产位于 assets/Tomato_Sorting_Workstation.blend。TS-F021 是中央检查果，部件和果实按功能组独立管理。\n')
bpy.context.window.scene=combined
save(ROOT/'.__sorting_review.blend')
# Drafts are rendered from the stored, fully populated combined scene.
for name,cc in [('sort-context-a',cam),('sort-context-b',alt)]:
    combined.camera=cc;combined.render.resolution_x=1008;combined.render.resolution_y=630;combined.cycles.samples=12;combined.render.filepath=str(D/'proofs'/(name+'.png'))
    print('Rendering proof',name,flush=True);bpy.ops.render.render(write_still=True,scene=combined.name)

