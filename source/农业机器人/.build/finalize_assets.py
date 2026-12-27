from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
from polish import finish_surfaces
from finishing import material_layout
from filaments import pedicel_hairs
setup_gpu();bpy.context.preferences.filepaths.save_version=0
finish_surfaces();S=bpy.context.scene
single='LA-017' in Path(bpy.data.filepath).name
berries=[o for o in S.objects if o.get('organ')=='berry'];pedicel_hairs(berries)
if single:
    S.name='02 | Single vine';S.view_settings.look='AgX - Medium High Contrast';S.view_settings.exposure=.12
    asset=next(c for c in bpy.data.collections if c.asset_data);asset.instance_offset=(0,0,.136)
    S.render.resolution_x=1600;S.render.resolution_y=2160;S.cycles.samples=110;S.render.filepath='//../renders/02_Specimen.png'
else:
    S.name='Fruit | ripening series';S.view_settings.look='AgX - Medium High Contrast';S.view_settings.exposure=-.32
material_layout();save(Path(bpy.data.filepath))
if single:render(S.camera,(1600,2160),ROOT/'renders'/'02_Specimen.png',110)

