from pathlib import Path
import bpy,sys,math
from collections import Counter
path=Path(bpy.data.filepath); scenes=list(bpy.data.scenes)
print('PROJECT',path.name)
for s in scenes:
    assert s.camera and s.render.engine=='CYCLES'
    print('SCENE',s.name,'CAM',s.camera.name,'SIZE',s.render.resolution_x,s.render.resolution_y,flush=True)
for im in bpy.data.images:
    if im.source=='FILE':assert im.packed_file and im.size[0]>0,(im.name,'image not embedded')
assert not list(bpy.data.libraries)
print('Packed file images',len([im for im in bpy.data.images if im.source=='FILE']))
if path.name.startswith('LinkAgent'):
    ov=bpy.data.scenes['01 | Greenhouse'];macro=bpy.data.scenes['03 | Picking workspace'];single=bpy.data.scenes['02 | Single vine']
    assert ov.objects.get('01 | Aisle overview') and macro.objects.get('03 | Picking workspace')
    assert set(ov.objects)==set(macro.objects)
    assert not(set(ov.objects)&set(single.objects))
    plants=[o for o in ov.objects if 'architecture_seed' in o];assert len(plants)==132 and len(set(o['architecture_seed'] for o in plants))==132
    fruits=[o for o in ov.objects if o.get('organ')=='berry']
    for f in fruits:
        assert f.parent.parent in plants and len(f.children)>=2 and f.get('pick_joint_truss_m') is not None
        assert any('Calyx' in c.name for c in f.children) and any('Pedicel' in c.name for c in f.children)
    print('PLANTS',len(plants),'FRUIT',len(fruits),'HARVEST STAGES',dict(Counter(f['maturity'] for f in fruits)),'FRUIT PER PLANT',min(sum(1 for a in p.children_recursive if a.get('organ')=='berry') for p in plants),max(sum(1 for a in p.children_recursive if a.get('organ')=='berry') for p in plants))
elif 'Library' in path.name:
    cc=[c for c in bpy.data.collections if c.asset_data]
    assert len(cc)==7
    print('COLLECTION ASSETS',[(c.name,round(next(o for o in c.objects if o.get('organ')=='berry').dimensions.x*1000)) for c in cc])
else:
    items=[o for o in scenes[0].objects if o.get('organ')=='berry']
    assert len(items)==24
    print('SPECIMEN FRUIT',len(items),'COMPOUND LEAVES',len([o for o in scenes[0].objects if o.name.startswith('Compound leaf')]))
print('AUDIT PASSED')

