from pathlib import Path
import sys
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D))
from base import *
from polish import *
from finishing import *
from filaments import pedicel_hairs
setup_gpu();bpy.context.preferences.filepaths.save_version=0
finish_surfaces();house_light();membrane();new_attachments();litter()
S.name='01 | Greenhouse'
hero=bpy.data.collections['R03-P04']
pedicel_hairs([o for o in hero.objects if o.get('organ')=='berry'])
wide=bpy.data.objects['01 | Aisle overview'];macro=bpy.data.objects['03 | Picking workspace']
wide.location=(.95,-7.025,2.31);point(wide,(-.31,1.50,1.40));wide.data.lens=20
cam_pose(macro,(-.26,-.83,.49),(.12,-.12,.48),(.122,-.154,.451),55,7.1)
S.view_settings.exposure=.35;S.render.resolution_x=2880;S.render.resolution_y=1800;S.cycles.samples=96
S.camera=wide;S.render.filepath='//renders/01_Greenhouse.png';material_layout()
# The camera scenes share the greenhouse collections, keeping edits in sync.
workspace=S.copy();workspace.name='03 | Picking workspace';workspace.camera=macro;workspace.render.resolution_x=2560;workspace.render.resolution_y=1704;workspace.cycles.samples=112;workspace.render.filepath='//renders/03_Picking_Workspace.png'
with bpy.data.libraries.load(str(ROOT/'assets'/'LA-017_Tomato_Plant.blend'),link=False) as (source,target):
    target.scenes=[source.scenes[0]]
single=target.scenes[0];single.name='02 | Single vine';single.render.filepath='//renders/02_Specimen.png'
notes=bpy.data.texts.new('项目导览 | Scene guide')
notes.write('''LinkAgent 番茄温室
────────────────────────────────────
场景菜单提供三个独立构图和输出规格。F12 渲染当前场景。
01 | Greenhouse         温室全景   2880 × 1800
02 | Single vine        单株肖像   1600 × 2160
03 | Picking workspace  果穗工作区 2560 × 1704

温室 8.84 m × 14.50 m，脊高 4.28 m，吊蔓钢索高 2.60 m。采用 6 行单干吊蔓栽培和独立滴灌支路。每行 22 株，名义株距 0.54 m。各行和各株都可通过集合单独显示或隐藏。

03 号机位拍摄 R03-P04 的第 1 果穗。选择 Fruit T01.xx 网格，可连同作为子对象的萼片和远端果柄一起移动。近端果柄和整条果穗留在植株上。果实的 maturity 属性记录成熟度，pick_joint_truss_m 用米记录果柄分离节点在本果穗坐标系内的位置。部分叶片和果体共享网格数据，局部改形可先使用 Make Single User。所有植株保留独立根对象。

独立资产放在工程旁的 assets 文件夹中。单株工程内的植株集合已标为资产。果实库提供 7 个可分别追加的资产集合，原点设在对应果实体心附近。

影像素材
Poly Haven 的 Kloofendal 48d Partly Cloudy 天光与 Dirt Floor 地面材质，CC0。贴图已打包。
https://polyhaven.com/a/kloofendal_48d_partly_cloudy
https://polyhaven.com/a/dirt_floor
栽培形式参考 University of Florida IFAS 高线番茄生产手册中的吊蔓、整枝和果穗管理说明。
https://ask.ifas.ufl.edu/publication/CV266
''')
bpy.context.window.scene=S
save(ROOT/'LinkAgent_Tomato_Greenhouse.blend')

