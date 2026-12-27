# LinkBot 双臂双手资产接收与接触几何重建

当前 Isaac Lab 训练与接触验收入口为 `bash run.sh`。固定工位使用 70 kg 估计配重、逐轴摩擦和随成熟度变化的果面模型；试次与逐果参数见[本版验收记录](corrected/ACCEPTANCE.md)。[机器人及全棚复现包](LinkBot_Greenhouse_Physics_Validated.zip) · [SHA-256 校验](LinkBot_Greenhouse_Physics_Validated.sha256)。以下保留几何重建和早期基线记录。

按实物描述建立的 [70 kg 固定工位配置](mass70/standalone.usda) 将附加质量分配给下部底盘和中央立柱。70 kg 是尚待称重的工程假设。[质量、质心与运行核验](mass70/README.md)

原有的 [24.35 kg 配置](dynamic/LinkBot_Tomato.usdc) 保留了 SDK 的基座质量，原始采摘试次和数值对应这一版本。[原验收记录](dynamic/ACCEPTANCE.md)

2026-11-22，固定上游 main 提交 `be70bb422e9b6587c41fd0f3ed64cba85c5f9f39`。本目录记录资产接收、外壳重建、参考姿态检查和首轮 Isaac Lab 接触验证。本页下列几何基准的装配为固定姿态，适合检查表面、作为碰撞基准以及对照后续可动机器人。[固定版本的上游仓库](https://github.com/hwzhanng/linkagent/tree/be70bb422e9b6587c41fd0f3ed64cba85c5f9f39)

| 本地入口 | 含义 |
|---|---|
| [原始资产目录](upstream/botSDK/urdf/) | 稀疏检出厂家原包、SDK 模型、项目 URDF、USD 和旧物理先验。目录保持上游 Git 版本。 |
| [外壳 USD](rebuilt/shells.usdc) | 71 件实际可视网格，无质量、关节、驱动、碰撞和材料配对。 |
| [装配与精细接触面](rebuilt/robot_contact.usda) | 从清洗后的三角面新建 61 个碰撞体。这个静态入口可直接在 Isaac Sim 打开。 |
| [凸包候选](rebuilt/robot_convex_candidate.usda) | 固定底座使用三角面，其余 60 件由 2,730 个闭合凸包覆盖，当前以固定姿态供比较。局部误差见下文。 |
| [几何与源文件清单](rebuilt/inventory.json) | 每个部件的源路径、SHA-256、匹配的厂家文件、位姿、尺寸、闭合性、旧碰撞情况及新凸包误差。 |
| [外壳预览](rebuilt/asset_overview.jpg) | 由干净外壳实际渲染的整机和右手。颜色采用统一的 CAD 展示材质。 |

## 取回了哪台机器人

使用正式组合包 `linkbot_bimanual_sdk_description`。机械臂为 LKLS73 双七轴，组合包中的左右手均使用 L20_8 外壳。上层任务代码另使用 G20 命令命名。供应商目录中还包含其他手型的工作站配方，此处采用了双 L20_8 几何。左右手通过各自的腕部法兰安装，装配参考取项目 URDF 的米制变换。与硬件的安装差异仍需独立核实。[源组合包](upstream/botSDK/urdf/02_project_derived/ros2_packages/linkbot_bimanual_sdk_description/README.md) · [法兰安装变换](upstream/botSDK/urdf/02_project_derived/ros2_packages/linkbot_bimanual_sdk_description/config/mounts.json)

源 URDF 含 71 个 link 和 70 个关节。其中 56 个为转动关节，14 个为固定连接。56 个转动关节中双臂占 14 个，双手各占 21 个，每手有 16 个独立指令关节和 5 个从动关节，合计 46 个独立指令。当前 USD 仅按照源关节坐标值全零展开几何，包含 mimic 偏置的运动学零位尚未用来驱动这些外壳。源树和 mimic 配对只存于清单供后续核对。

71/71 个组装 STL 都在厂家原始目录找到 SHA-256 完全相同的文件，合计 64 种不同文件内容、1,255,764 个三角面（逐部件累计）。装配参考姿态的外包尺寸约为 0.570 × 0.570 × 1.326 m。按照米制 STL 合并共点顶点后，30/71 件满足每条边由两个面共享的闭合条件，41 件有开放边或非流形边。未闭合的 CAD 外形不支持直接按均匀实心体估算整机质量、质心和惯量。

## 原物理和本次处理

- 原组合 URDF 的 71/71 个 link 均使用与可视网格相同的 STL 和变换作为碰撞输入。独立读取已组合的 USD 后，标准版和 `training_mass1kg` 普通入口都有 71 个启用碰撞的部件，而 `training_mass1kg_physics_v1` 仅有右手 12 个启用，另外 59 个关闭。这个差异属于具体入口。旧仓库还附有继承该碰撞集合的 v1 参数覆盖层。[旧先验说明](upstream/robot_assets_physical_prior_v1/README.md) · [USD 逐入口审核](rebuilt/inventory.json)
- 每手有 5 个固定末端小网格，外包尺寸约 1 × 2 × 1 mm，源组合 URDF 每件赋值 0.010 kg。十个小网格保留可视和坐标用途，真实接触面放在各自相邻的实体末节。拇指取 `thumb_link4`，其余四指取各自的 `*_link3`。旧质量、惯量、摩擦、驱动和禁碰规则未导入新层。
- 由实体外壳新建精细三角面时合并共点顶点，剔除 1,197 个退化或重合的三角面，保留原有孔隙与装配开口。底座、双臂、腕部法兰、双掌和手指均有碰撞面。精细入口采用固定三角面。运动刚体需要可用于关节动力学的碰撞表示。
- 凸包候选从源 STL 独立分解，底座固定，薄环法兰单独处理，手指末节分配更多凸包。对 60 个凸包部件逐件进行 10 个方向、每方向 34 × 34 的首碰射线比较。统计在双方都命中时的绝对深度差，并单列漏碰和多碰。十个真实指端的逐件 P95 为 1.58–2.59 mm，最差臂节为 R2 的 13.31 mm。这些数值对照数字外壳，未包含实物形状误差。凸包候选尚不足以作为毫米级接触真值。[各部件误差及分解参数](rebuilt/inventory.json)

## 实际检查

参考姿态下用 Blender 的三角形 BVH 检查 61 个实体的 1,830 对组合。134 对包围盒重叠，28 对出现三角面交叠。其中 26 对为直接相连的部件，另 2 对分别是左右第七臂节与同侧手掌，两者均经法兰固定相连。检测没有加人为间隙，交叠也包括装配内表面或贴合处。未按此表永久屏蔽接触。关节运动全程的自碰撞仍待检查。[逐对记录](rebuilt/reference_pose_intersections.json)

在 Isaac Lab 2.3.2 / Isaac Sim 5.1.0 的 CPU PhysX 中分别加载两套新装配。另将同一 USD 的各部件分别引用到独立位置，避免邻件遮住探测射线。两个版本均有 61/61 个部件被实际场景查询命中。对 10 个独立真实末节，每件上方各放一个半径 4 mm、质量 20 g 的动态球，初始球底间隙 30 mm，以 480 Hz 推进 144 步。两种版本都是 10/10 测得接触反力，精细三角面的首次接触均出现在 77.1 ms。这项检查覆盖引擎烹制后的碰撞面和小球接触，只检查了给定方向。未赋予或校准真实指腹顺应性与摩擦，未执行主动抓取。[精细接触原始结果](rebuilt/robot_contact_isaac.json) · [凸包接触原始结果](rebuilt/robot_convex_candidate_isaac.json)

后续接入灵巧手训练时，需要在独立动力学层重建刚体、质量和惯量、关节轴与限位、被动联动及驱动，区分真实指腹与硬壳的材料，再验证活动范围、自碰撞及与番茄的力传递。上述固定装配和探球试验不提供真机指力或训练成功率。

## 复现

以下命令在本目录运行。`upstream` 为原始 Git 检出，脚本可直接使用，也可按下列方式重取。生成脚本使用 Python 3.12 及 [依赖版本](requirements-surfaces.txt)，产物保存在 `rebuilt`。运行时只需保留所选入口及其两个相对引用的 USDC 文件。核查本次产物可执行 `sha256sum -c rebuilt/SHA256SUMS`。

```bash
git clone --depth=1 --filter=blob:none --no-checkout https://github.com/hwzhanng/linkagent upstream
git -C upstream sparse-checkout set botSDK/urdf robot_assets_physical_prior_v1 config
git -C upstream fetch --depth=1 origin be70bb422e9b6587c41fd0f3ed64cba85c5f9f39
git -C upstream checkout --detach be70bb422e9b6587c41fd0f3ed64cba85c5f9f39
uv venv --python 3.12 .work/env
uv pip install --python .work/env/bin/python -r requirements-surfaces.txt
OPENBLAS_NUM_THREADS=1 .work/env/bin/python build_surfaces.py
```

用本机现有 Blender 和 Isaac Lab 重跑参考姿态与接触台架。

```bash
blender_bin=/home/descfly/linkagent/physics/.tools/blender-5.2.1-linux-x64/blender
lab_py=/home/descfly/linkagent/physics/.tools/isaac/bin/python
"$blender_bin" -b -P check_rest_intersections.py
"$blender_bin" -b -P preview_shells.py
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1
"$lab_py" verify_contacts.py --headless --asset robot_contact
"$lab_py" verify_contacts.py --headless --asset robot_convex_candidate
```
