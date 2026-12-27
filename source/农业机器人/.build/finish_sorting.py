from pathlib import Path
import sys,bpy
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from sort_cassette import *
from base import setup_gpu
p=Path(bpy.data.filepath);studio=bpy.data.scenes['04 | Sorting workstation']
bpy.context.window.scene=studio
fit_cassette();bpy.context.preferences.filepaths.save_version=0
if p.name.startswith('Tomato_'):
    setup_gpu();bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True)
    bpy.ops.render.render(write_still=True,scene=studio.name)
else:
    ov=bpy.data.scenes['01 | Greenhouse']
    mix=bpy.data.scenes.get('05 | Harvest and sorting')
    if mix is None:
        mix=bpy.data.scenes.new('05 | Harvest and sorting')
        for c in ov.collection.children:mix.collection.children.link(c)
        mix.collection.children.link(bpy.data.collections['TS photography | Packhouse views'])
    mix.use_fake_user=True
    mix.unit_settings.system='METRIC';mix.unit_settings.length_unit='METERS';mix.world=ov.world
    mix.view_settings.view_transform=ov.view_settings.view_transform;mix.view_settings.look=ov.view_settings.look;mix.view_settings.exposure=ov.view_settings.exposure
    mix.render.engine='CYCLES';mix.cycles.device='GPU';mix.cycles.samples=88;mix.cycles.use_denoising=True;mix.cycles.max_bounces=8;mix.cycles.transparent_max_bounces=8;mix.cycles.sample_clamp_indirect=4
    mix.render.resolution_x=2880;mix.render.resolution_y=1800;mix.render.resolution_percentage=100;mix.render.image_settings.file_format='PNG';mix.render.image_settings.color_mode='RGB'
    mix.render.filepath='//renders/05_Greenhouse_Sorting.png'
    cam=bpy.data.objects['05 | Harvest and grading']
    cam.location=(-3.05,-10.65,1.89);aim=(-1.31,-7.15,1.09);point(cam,aim);cam.data.lens=29.5;cam.data.shift_y=-.093
    cam.data.dof.focus_distance=(V((-1.6,-7.70,1.02))-cam.location).length;cam.data.dof.aperture_fstop=6.3
    mix.camera=cam;mix['workspace']='TS-01 / harvest headhouse';mix['overall_dimensions_m']=[8.84,18.125,4.28]
    bpy.context.window.scene=mix;bpy.context.view_layer.update()
    print('SCENES AT SAVE',[(s.name,s.users,s.use_fake_user) for s in bpy.data.scenes],bpy.context.window.scene.name,flush=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True)

