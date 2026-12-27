# LinkAgent 全温室采摘仿真

`greenhouse` 同时加载源温室的 132 株、2,992 颗在株果和分拣台的 36 颗散果。每颗在株果保留源 Blender 的唯一 `organ_id`、位姿、成熟度和离层连接点。整棚包含 638 条果穗枝、264 条侧枝、2,759 片复叶。动力学使用 Isaac Lab 2.3.2 与 Isaac Sim 5.1，RTX 回放使用 Isaac Sim 6.0.1。

[论文用物理建模与验证记录](paper/PHYSICS_METHODS.md) · [Isaac Lab 训练采样开销实测](results/training_cost/README.md)

## 灵巧手接触用全棚

[可直接打开的全棚场景](scenes/greenhouse_hand_standalone.usda) · [灵巧手项目引用的温室资产](scenes/greenhouse_hand.usda) · [逐颗压缩和摩擦参数](results/hand_contact/fruit_contacts.csv) · [Isaac Lab 实测与灵巧手接入方法](results/hand_contact/README.md)

场景的 3,028 颗果实都带有可运动的果面碰撞体。导入后即可发生果面接触。接入灵巧手时，将指腹碰撞体绑定到对应材料，并用配套的植株更新接口推进果穗受力与断离。早期采摘录像和成功率使用当时版本的材料参数。

## 相机引导的在株采摘

[播放遮挡红熟果采摘试验](results/harvest/occluded_cluster_isaac_sim.mp4) · [全棚试验报告](results/harvest/README.md) · [每株结果与回放路径](results/harvest/field_trials.csv) · [材料与断离标定](PARAMETERS.md)

RGB 与光轴深度来自同一台虚拟相机。程序根据种植行列安置两次取景，通过红色像素、点云法线和球面拟合估算果心。末端依据估算位置、手指位置和实测接触载荷动作。源果心和成熟度用于事后计分。夹具为笛卡尔腕部与两根有质量的滑动手指。限力模式含导向架、腕部柔顺支座和弧面指垫。录像保留标准进近、不同步长复测和低摩擦偏心工况。

全棚按相邻作业区分批求解。每个作业区加载全部作业株的精细果面，保留能触及的相邻株和环境碰撞。每株在双视角下选择一个红色候选。保存 240 Hz 力和果心轨迹、30 Hz 器官与夹具位姿、果面压缩、邻果接触和离层事件。末段 0.45 s 内双指接触超过 70%、目标在进近后断离、沿退出方向移动超过 75 mm 且定位误差小于 45 mm，记一次机械采摘成功。误摘成熟度、邻果接触和其他果实断离另行计数。录像以 0.8 倍速回放实测位姿，开头显示每次用于定位的真实渲染观测。

从仓库根目录可以重跑以下命令。

```bash
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
physics/.tools/isaac-view/bin/python physics/observe_crop.py --all
physics/.tools/isaac/bin/python physics/pick_cluster.py --headless --plant R03-P04 --full-material --tag measured_approach --record
physics/.tools/isaac/bin/python physics/pick_cluster.py --headless --plant R03-P04 --full-material --hz 480 --tag measured_480hz --record
physics/.tools/isaac/bin/python physics/pick_cluster.py --headless --plant R03-P04 --full-material --grip 3 --offset .014 --mu-scale .65 --tag measured_slip --record
physics/.tools/isaac/bin/python physics/pick_cluster.py --headless --plant R03-P04 --full-material --standoff .165 --hz 960 --tag measured_close_960hz --record
physics/.tools/isaac-view/bin/python physics/film_cluster.py
physics/.tools/isaac/bin/python physics/run_harvest_field.py
python3 physics/summarize_harvest.py
```

`film_cluster.py --runs verified_R01_01_11 --plant R01-P03 --movie /tmp/plant03.mp4` 可用全棚记录单独渲染指定试次。交互查看时，`--soft-plant R03-P04` 开启一整株果面，`--soft-all` 开启全棚与台面果面，后者需按全部面片及关节预留内存。全棚量化结果采用分批运行。

## 运行与回放

在 `/home/descfly/linkagent` 执行下列命令。

[播放整棚巡览（1080p，含章节）](results/greenhouse_isaac_sim_tour.mp4)。镜头从棚外和临时移开棚膜的俯视图进入六行种植区，经过滴灌槽和果穗，最后拍摄 TS-01 的来料盘、滚筒、检查垫和三只分级筐。巡览镜头使用 Isaac Sim 6.0.1 RTX。叶片接触和果柄断离逐帧取自整棚 240 Hz 运行，台上 TS-F021 的落果镜头取自独立的 240 Hz 分拣台工况。动作之间按实跑位姿插值回放。

```bash
# 图形界面。Play 后可观察整棚。
./physics/view.sh --scene greenhouse

# 每株选一颗，然后对余下的每颗果实施加载荷，保存实测位姿。
./physics/launch.sh --scene greenhouse --device cpu --hz 240 --test --all-fruits --save-poses

# 对任意果实做定向采摘，可重复传入 --pick。
./physics/launch.sh --scene greenhouse --device cpu --hz 240 --test --pick R03-P04/T01.03

# 从指定运行的 PhysX 位姿和断离记录生成慢动作。
./physics/view.sh --replay physics/results/canopy_240hz_cpu_all.json

# 用已保存的两段物理轨迹重新拍摄整棚巡览。
./physics/view.sh --tour

# 单独重跑分拣台 10 厘米落果试验，刷新巡览使用的 36 颗台面果实轨迹。
OMNI_KIT_ACCEPT_EULA=YES ./physics/.tools/isaac/bin/python physics/record_inspection_drop.py --headless
```

精细抓取时，用下面的命令查看或复现实跑。

```bash
# 图形界面下让指定在株果和台面果显示实时接触压痕
./physics/view.sh --scene greenhouse --soft-fruit R03-P04/T01.03 --soft-fruit TS-F021

# 七个成熟度分别在等尺寸双指夹具中加载、保持、卸载
OMNI_KIT_ACCEPT_EULA=YES ./physics/.tools/isaac/bin/python physics/grip_fruit.py --headless --hz 480

# 原分拣台的夹紧、提升和放回，以及相同位姿的 RTX 近景
OMNI_KIT_ACCEPT_EULA=YES ./physics/.tools/isaac/bin/python physics/grasp_station.py --headless
OMNI_KIT_ACCEPT_EULA=YES ./physics/.tools/isaac-view/bin/python physics/film_grasp.py
```

[夹持近景](results/elasticity/station_grasp_isaac_sim.mp4) · [实测夹持力和提升高度](results/elasticity/station_grasp_480hz.json) · [七档压缩曲线](results/elasticity/grip_force_displacement.png) · [七档压缩原始记录](results/elasticity/grip_cpu_480hz.json) · [全部果实材料覆盖](results/elasticity/coverage.json)

整棚可用 `--hz 480` 复测相同步骤。精细双平板定量对照在 CPU 上采用 480 Hz，在 GPU 上采用 `--device cuda:0 --hz 960`。实跑会读取 `build/` 中的器官表、`scenes/` 中的 USD 以及本目录的参数与运行脚本。完整项目保留这三个部分。单独打开 USD 可以查看几何、质量、原生约束和材料。果穗枝受载侧摆和曲率断裂需要随项目运行控制器。

[四视图实跑回放](results/greenhouse_harvest_replay.mp4) · [实跑截帧](results/greenhouse_harvest_frame.png) · [240 Hz CPU 记录](results/canopy_240hz_cpu_all.json) · [480 Hz CPU 记录](results/canopy_480hz_cpu_all.json) · [文献与参数](PARAMETERS.md)

## 物理模型

- **果实与果柄**。按原果皮闭合网格计算质量、质心、惯量，逐颗应用真实尺度和朝向。果皮碰撞使用每种网格的凸壳，果柄使用沿源中心线的胶囊。离层的转动弹簧连接果穗枝和果实，在局部表示弯曲。离层以下的两段原果柄随果体运动。全部果皮按七档成熟度使用柔顺接触。用 `--pick` 指定目标或用 `--soft-fruit` 添加果实，会启用 26 个可独立径向压缩的接触面片，果面网格随载荷变形和回弹。当前模型适用于可逆压缩，损伤与撕裂尚待标定。
- **断离**。根据果柄材料轴的实际伸长计算拉力。相对轴向扭角随时间连续累积，分别检查扭角对应的拉断载荷、纯扭矩阈值和弯矩阈值，任一达到即断离。各成熟度的参数和跨品种换算见材料表。原生关节保留过载释放。
- **复叶与侧枝**。每片复叶和每条侧枝都是带弹性根部约束的独立刚体。侧枝上的嫩叶连接到实际侧枝。复叶逐小叶构建碰撞面，整片复叶随叶柄转动。主茎沿源中心线建碰撞并按吊蔓支承固定。
- **果穗枝**。果面接触冲量按真实接触点传至所属果穗。用三个根部转角表示果穗侧摆、俯仰和横滚。果柄扭转对果实与支座施加反向力矩，果实断离后移除其惯量、自重与接触传力路径。整穗的分布弯曲仍由集中根部弹簧近似。
- **作业环境**。棚内土面、分拣混凝土、栽培基质、排水槽及其支架保留碰撞。14,782 对源几何近接器官在初态抑制碰撞，各代理包围盒完全分开并留出 1.2 mm 余量后恢复，之后由 PhysX 检测接触。复叶按小叶碰撞，细毛和花瓣保留显示几何。

## 指定器官加载验证方法

在全重力 9.81 m/s² 下静置 2 秒。随后用三个有质量的球形探针分别推压复叶、侧枝和果穗枝，再撤回。探针由力控制跟随轨迹，报告记录目标对实际传递的接触冲量、每步折算力、器官末端位移和撤回后的残余位移。瞬时峰值力对步长敏感。

在 132 株上确定性选取各一颗目标，覆盖不同成熟度，先施加 0.55 N 的水平预载。在观察果 R03-P04/T01.03 上单独施加弯矩，其余目标承受逐步增加的向下拉力。断离后使用虚拟夹持器承托和退出。随后同时加载余下的 2,860 颗，核对原生刚体路径、断离事件集合、分组、非目标断离数和质量。直接力加载检验机械响应。尚未验证带手指的机器人能抵达并抓住每颗果，也未测量真实采摘力预测误差。

JSON 保留每个断离关节的物理步、机制、加载目标、接触和位姿摘要。相邻 NPZ 保留回放所用器官的实测位姿。视频突出显示四个作业部位，每秒取 40 个仿真位姿，以 12 fps 回放，画面标注原始仿真时间。

## 早期单轴果穗版本的回归记录

三次运行各自加载 132 株、2,992 颗在株果、2,992 个离层、2,759 片复叶、264 条侧枝、638 条果穗枝和台上 36 颗散果。逐一核对 USD 中的 2,992 个离层关节名，三次运行的断离事件集合均与之相符。

| 设备与频率 | 静置掉果 | 首轮目标断离 | 首轮误脱 | 两轮合计断离 | 观察果弯断时刻¹ | 脱离后退出距离² |
|---|---:|---:|---:|---:|---:|---:|
| [CPU 240 Hz](results/canopy_240hz_cpu_all.json) | 0 | 132/132 | 0 | 2,992/2,992 | 1.438 s | 50.1 mm |
| [CPU 480 Hz](results/canopy_480hz_cpu_all.json) | 0 | 132/132 | 0 | 2,992/2,992 | 1.435 s | 52.5 mm |
| [GPU 240 Hz](results/canopy_240hz_cuda0_all.json) | 0 | 132/132 | 0 | 2,992/2,992 | 1.433 s | 54.6 mm |

¹ 从预热静置结束起计。三次各有一颗由弯矩触发断离，2,991 颗由 PhysX 约束反力触发。² 以观察果断离位置为起点，统计第二轮开始前的最大位移。

CPU 240 Hz 时，三个受探针接触的器官末端最大位移依次为复叶 72.4 mm、侧枝 36.5 mm、果穗枝 33.7 mm。探针撤回后，观测窗口内分别回到距初始位置 3.03 mm、3.03 mm、0.09 mm 处。另在温室另一端单独指定 R06-P22/T05.01，只断离该果，其余 2,991 颗仍连接。[指定单果记录](results/canopy_240hz_cpu_selected.json)

## 重新构建

```bash
cd /home/descfly/linkagent/physics
.tools/blender-5.2.1-linux-x64/blender -b -t 8 --disable-autoexec --python-exit-code 1 -P extract_canopy.py
OPENBLAS_NUM_THREADS=1 .tools/usd/bin/python build_canopy.py
.tools/usd/bin/python compose.py
```

已有分拣台、棚膜材质色带和基础资产的构建方法保存在[原刚体基线说明](README_rigid.md)。原来的 24 果作业区整棚入口已另存为 `greenhouse_rigid`。独立的 `plant`、`greenhouse_pick`、`sorting`、`fruit_library` 仍可运行原有基线。

逐器官源坐标见 [canopy_organs.json](build/canopy_organs.json)，逐器官物理数值见 [canopy_physics_values.json](build/canopy_physics_values.json)，运行参数见 [canopy_parameters.json](canopy_parameters.json)。
