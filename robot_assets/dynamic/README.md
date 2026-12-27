# LinkBot LKLS73 双臂与 L20_8 双手

在 Isaac Sim 中可直接打开带地面、照明、相机和物理场景的 [standalone.usda](standalone.usda)，点击 Play，或在自己的任务中引用同目录的 **[LinkBot_Tomato.usdc](LinkBot_Tomato.usdc)**。LinkBot_Tomato.usdc 已将机器人视觉、碰撞和机构合成为单个文件，可直接复制。根节点是 `/Robot`，米、千克、Z 向上，基座固定。双臂各七轴，双手各 16 个指令通道。逐部件质量、惯性张量、关节范围、从动关系、驱动和指腹参数在 [参数账本](parameters.json)。可检索的 [参数变化表](parameter_changes.csv) 收录旧值、新值、单位、模型归属和证据等级。六项实跑结果和适用范围见 [验收报告](ACCEPTANCE.md)。

## 加到 Isaac Lab 中

Kit 启动后、在已有的 SimulationContext 创建后引入本目录的 `robot.py`。下例将 CAD 装配原点置于世界原点。台面或温室的布置可通过 `spawn` 的 `position`（米）和 `yaw_degrees` 指定。

```python
from robot import Robot, spawn

spawn(sim.stage, "/World/Robot", position=(0.0, 0.0, 0.0))
sim.reset()
robot = Robot(sim)
robot.reset()
q = robot.home.clone()
q[robot.active.index("R4_Joint")] += 0.1
robot.command(q)
sim.step(render=False)
```

`robot.active` 给出 46 个通道的顺序。控制接口用弧度。USD 角驱动使用度，生成器中已换算角刚度和阻尼。被动轴和指腹滑块保留在原生张量状态中。腕部反力可从 `get_link_incoming_joint_force()` 读取，左右腕的载荷接收件分别为 `left_hand_base_link` 和 `right_hand_base_link`。解读时保留参考坐标、符号、惯性与重力分量。

## 在温室里使用

完整复现包提供温室和逐果参数。在 `sim.reset()` 之前用 `load_greenhouse(sim.stage, "R06-P22")` 加载一株，或传入多个植株 ID。省略第二个参数可加载全部 132 株。选择单株会对场景启用 population mask，适用于单独的训练工作区。机械臂为固定底座，挂载位置应随选定的行、工位和可达空间设置。

```python
from greenhouse_robot import load_greenhouse
from robot import Robot, spawn

load_greenhouse(sim.stage, "R02-P03")
spawn(sim.stage, position=(-2.468835, -3.733473, 1.245), yaw_degrees=90)
sim.reset()
robot = Robot(sim)
robot.reset()
from hand_greenhouse import CanopyInteraction

canopy = CanopyInteraction(sim)
robot.command(robot.home)
canopy.step()  # 包含一个原生物理步以及离层、传力和再接触更新
canopy.close()
```

## 复现实验

本机运行集成使用 Isaac Lab 2.3.2、Isaac Sim 5.1 和 CPU PhysX。打开普通 USD 可独立查看和操纵机器人。温室联动还需执行 `CanopyInteraction.step()`，负责器官断离和重新接触。已有项目在 `/home/descfly/linkagent/physics`。完整证据包包含构建各层、运行用的温室和相机输入。换机器时，设置 `LINKBOT_CROP` 指向包中的 `physics`，`LINKBOT_ISAAC_PYTHON` 指向装好对应 Isaac Lab 的解释器，`LINKBOT_USD_PYTHON` 指向具备 USD 和几何构建依赖的解释器。同一物理场景只设一套求解器和重力。

```bash
cd robot_assets/dynamic
export LINKBOT_RESULTS="$PWD/results/reproduction"
export LINKBOT_APPROACH=lateral
LINKBOT_FREE_FIXTURE=1 ./run.sh bench --hz 480
LINKBOT_FREE_FIXTURE=1 ./run.sh free --hz 480
./run.sh balance --hz 480
./run.sh geometry
./run.sh sweep --hz 480
./run.sh servo --hz 480
./run.sh material --hz 480
./run.sh pinch --hz 480
./run.sh fruit --hz 480
./run.sh crop --hz 480
./run.sh control --hz 480
./run.sh whole --hz 480
```

自由机构辨识使用 `LINKBOT_FREE_FIXTURE=1 ./run.sh bench --hz 480`，保留成品刚体、质量和关节，在无环境接触条件下识别驱动。自碰、整棚和采摘测试加载完整碰撞。侧向进场使用 `export LINKBOT_APPROACH=lateral`。以 960 替换 480 可复跑第二步长，指腹夹压另有 1920 Hz 对照。原生大球首碰另运行 `./run.sh probe_scale` 并用几何环境执行 `probe_scale.py "$LINKBOT_RESULTS"`。先运行 `crop` 后运行同频 `control`，对照会逐步重放对应试次的全部电机指令。使用在 Isaac Sim 6.0.1 环境中的 Python 执行 `film.py --run reproduction/crop480` 可从原始轨迹渲染视频。首帧的目标像素来自存档图像，世界坐标由 RGB-D 球面拟合求出。观察角度、安装方位和接近试次均记录在 `motion.json`。对照包中的精细分片指端是 LinkBot_SI.usdc。用 LINKBOT_ASSET 指向它可重复该版本。成品不加载对照层。整棚测试使用完整场景，遮挡采摘采用包含一整株、所有果实和邻近设施的工作区。

## 成品与复现包中的构建层

| 文件 | 内容 |
|---|---|
| `LinkBot_Tomato.usdc` | 含双臂、双手、柔顺指腹和连续承压碰撞面的自包含成品 |
| `LinkBot_SI.usdc` | 同一刚体和驱动的精细分片指端对照，仅在复现包中提供 |
| `precision.usda`、`cad_housings.usdc` | 硬壳 CAD 分片的重建配置 |
| `tip_exterior.usdc`、`digit_skin.usdc` | 限定为外露 CAD 表面的指端及独立承压区 |
| `linkbot.usda` | 共用同一指腹的较低计算量版本 |
| `segmented.usdc` | 依 CAD 空腔分割的指腹承压面，保留材料绑定 |
| `robot.usda` | 十个机械从动轴的折算惯量 |
| `robot.usdc` | 连通机构、刚体、低层外壳碰撞、弹性指腹和驱动 |
| `../rebuilt/shells.usdc`、`../rebuilt/convex_geometry.usdc` | 原始视觉外形及固定基座引用 |
| `certify.py`、`results/finite` | 数值归约、对照、原始时序及核对依据 |

原始仓库版本为 `be70bb422e9b6587c41fd0f3ed64cba85c5f9f39`。机器人与果实接触所依赖的工程假设和文献条件在验收报告中列出。[上游资产](https://github.com/hwzhanng/linkagent/tree/be70bb422e9b6587c41fd0f3ed64cba85c5f9f39)
