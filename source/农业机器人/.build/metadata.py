from pathlib import Path
import bpy
from mathutils import Vector
p=Path(bpy.data.filepath);bpy.context.preferences.filepaths.save_version=0
for s in bpy.data.scenes:
    if s.name.startswith('02 |'):
        cam=s.camera;cam.name='02 | Individual vine';cam.data.name='Specimen portrait | 60 mm'
    if s.name.startswith('03 |'):continue
    for o in s.objects:
        if o.get('organ')!='berry' or o.parent is None:continue
        leader=o.parent.parent
        plant_id=leader.name.split(' | ')[0]
        slot=o.name.split(' | ')[0].replace('Fruit ','')
        o['organ_id']=plant_id+'/'+slot
# Check harvest editing on evaluated world matrices without recording a pose change.
if p.name.startswith('LinkAgent'):
    scene=bpy.data.scenes['01 | Greenhouse'];bpy.context.window.scene=scene
    f=next(o for o in scene.objects if o.get('organ_id')=='R03-P04/T01.03')
    twig=next(o for o in f.parent.children if o.name.startswith('Peduncle |'))
    original=f.location.copy();bpy.context.view_layer.update()
    before=[o.matrix_world.translation.copy() for o in f.children];stem_before=twig.matrix_world.copy()
    f.location+=Vector((.08,.01,.01));bpy.context.view_layer.update()
    assert all((p0-o.matrix_world.translation).length>.079 for p0,o in zip(before,f.children))
    assert twig.matrix_world==stem_before
    f.location=original;bpy.context.view_layer.update()
    print('Pose test passed',f['organ_id'],len(f.children))
bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True)

