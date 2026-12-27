from pathlib import Path
import bpy,sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import V,point,ROOT
s=bpy.context.scene;p=Path(bpy.data.filepath);bpy.context.preferences.filepaths.save_version=0
def load_preview(asset,png):
    with bpy.context.temp_override(id=asset):
        result=bpy.ops.ed.lib_id_load_custom_preview(filepath=str(png))
    assert 'FINISHED' in result
assets=[c for c in bpy.data.collections if c.asset_data]
if 'Library' in p.name:
    s.cycles.device='CPU';s.render.threads_mode='FIXED';s.render.threads=4
    cam=s.camera;position=cam.location.copy();rot=cam.rotation_euler.copy();lens=cam.data.lens
    siz=(s.render.resolution_x,s.render.resolution_y,s.cycles.samples,s.render.filepath)
    s.render.resolution_x=192;s.render.resolution_y=192;s.cycles.samples=12
    for c in assets:
        berry=next(o for o in c.objects if o.get('organ')=='berry')
        for other in assets:other.hide_render=other!=c
        r=berry.scale.x;target=berry.location+V((0,0,.13*r));cam.location=target+V((3.05,-5.21,2.97))*r;cam.data.lens=85;point(cam,target)
        op=D/'proofs'/(c.name.split(' | ')[0]+'.png');s.render.filepath=str(op);bpy.ops.render.render(write_still=True);load_preview(c,op)
    for c in assets:c.hide_render=False
    cam.location=position;cam.rotation_euler=rot;cam.data.lens=lens;s.render.resolution_x,s.render.resolution_y,s.cycles.samples,s.render.filepath=siz
    s.cycles.device='GPU';s.render.threads_mode='AUTO'
else:
    for c in assets:load_preview(c,D/'proofs'/'single-final.jpg')
bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True)
print('Embedded previews',[(c.name,tuple(c.preview.image_size)) for c in assets])

