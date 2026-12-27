# LinkBot 番茄温室资产

用于农业 RSI 采摘和分拣的同一套全棚环境。这里保存 Blender 可编辑工程、Isaac Sim 场景、机器人与果实接触模型、构建输入、原始发布包和当前工位配置。资产快照日期为 2026-12-27。

![全棚与分拣工位](source/农业机器人/renders/05_Greenhouse_Sorting.png)

## 选入口

| 用途 | 文件 | 范围 |
| --- | --- | --- |
| 编辑大棚 | [Blender 主工程](source/农业机器人/LinkAgent_Tomato_Greenhouse.blend) | 全棚、单株、采摘、分拣、综合场景共 5 个场景 |
| 修改独立资产 | [单株](source/农业机器人/assets/LA-017_Tomato_Plant.blend) · [7 种成熟阶段果实](source/农业机器人/assets/Tomato_Fruit_Library.blend) · [分拣台](source/农业机器人/assets/Tomato_Sorting_Workstation.blend) | 含独立网格、材质、果柄和萼片 |
| 查看精细接触全棚 | [greenhouse_hand_standalone.usda](isaac/LinkBot_Greenhouse/physics/scenes/greenhouse_hand_standalone.usda) | 带物理场景的全棚入口。下游程序可引用 [greenhouse_hand.usda](isaac/LinkBot_Greenhouse/physics/scenes/greenhouse_hand.usda) |
| 查看整棚刚体版 | [greenhouse_rigid.usda](isaac/LinkBot_Greenhouse/physics/scenes/greenhouse_rigid.usda) | 保留全棚布局，R03-P04 的 24 颗果和台面 36 颗参与动力学 |
| 查看植株、分拣和单体 | [完整 USD 目录](isaac/LinkBot_Greenhouse/physics/scenes/) | 含 greenhouse.usda、plant.usdc、sorting.usdc、fruit_library.usdc、背景、植被、逐株接触和材质层 |
| 查看机器人 | [standalone.usda](isaac/LinkBot_Greenhouse/robot/standalone.usda) · [CPU/GPU 模型及参数](isaac/LinkBot_Greenhouse/robot/) | 双臂双手本体、关节、安装、支撑及摩擦参数 |
| 接入当前农业 RSI | [原始 ContactCandidate 包](robot_assets/LinkBot_Greenhouse_GPU_ContactCandidate_20261203.zip) · [工位索引](rsi/layouts.json) | 6 个采摘订单、4 个分拣订单使用的场景与复位配置 |

## 版本索引

所有版本均已纳入 `main` 历史。点击标签可浏览对应交付快照。每个标签根目录的 `VERSION.json` 记录原包路径、字节数和 SHA-256。五个 Isaac 温室版本使用相同的展开目录，便于直接比较 [CPU 到现用版的变动](https://github.com/hwzhanng/linkbot-greenhouse-assets/compare/isaac-physics-validated...isaac-gpu-contact-candidate-20261203)。

| Git 标签 | 内容 | 原始发布包 |
| --- | --- | --- |
| [isaac-gpu-contact-candidate-20261203](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/isaac-gpu-contact-candidate-20261203) | 现用 GPU 接触版 | [LinkBot_Greenhouse_GPU_ContactCandidate_20261203.zip](robot_assets/LinkBot_Greenhouse_GPU_ContactCandidate_20261203.zip) |
| [isaac-gpu-20261203b](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/isaac-gpu-20261203b) | GPU 更新版 20261203b | [LinkBot_Greenhouse_GPU_20261203b.zip](robot_assets/LinkBot_Greenhouse_GPU_20261203b.zip) |
| [isaac-gpu-20261203](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/isaac-gpu-20261203) | GPU 视觉更新版 | [LinkBot_Greenhouse_GPU_20261203.zip](robot_assets/LinkBot_Greenhouse_GPU_20261203.zip) |
| [isaac-gpu](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/isaac-gpu) | 全棚 GPU 初版 | [LinkBot_Greenhouse_GPU.zip](robot_assets/LinkBot_Greenhouse_GPU.zip) |
| [isaac-physics-validated](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/isaac-physics-validated) | 全棚 CPU 物理验收版 | [LinkBot_Greenhouse_Physics_Validated.zip](robot_assets/LinkBot_Greenhouse_Physics_Validated.zip) |
| [robot-lkls73-l20-70kg-estimate](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/robot-lkls73-l20-70kg-estimate) | 70 kg 估计配重版 | [LinkBot_LKLS73_L20_70kg_estimate.zip](robot_assets/LinkBot_LKLS73_L20_70kg_estimate.zip) |
| [robot-isaac-reproduction](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/robot-isaac-reproduction) | 机器人与原始 Isaac 资产复现包 | [LinkBot_Isaac_reproduction.zip](robot_assets/LinkBot_Isaac_reproduction.zip) |
| [robot-lkls73-l20](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/robot-lkls73-l20) | 双臂双手动力学原包 | [LinkBot_LKLS73_L20.zip](robot_assets/LinkBot_LKLS73_L20.zip) |
| [blender-20261121](https://github.com/hwzhanng/linkbot-greenhouse-assets/tree/blender-20261121) | Blender 全棚、分离工程、素材与原始交付包 | [LinkAgent_番茄温室资产与预览.zip](source/农业机器人/LinkAgent_番茄温室资产与预览.zip) |

只需要某一版时，直接指定标签进行浅克隆。

```bash
git lfs install
git clone --depth 1 --branch isaac-gpu-contact-candidate-20261203 https://github.com/hwzhanng/linkbot-greenhouse-assets.git greenhouse-contact
```

## 下载

大文件使用 **Git LFS**。建议用 Git 克隆，网页的 Download ZIP 可能只包含指针。全量资产检出约 7.50 GB，另需 Git 和 LFS 缓存空间。

```bash
git lfs install
git clone https://github.com/hwzhanng/linkbot-greenhouse-assets.git
cd linkbot-greenhouse-assets
git lfs pull
python3 tools/verify.py --deep
```

只取主工程和当前运行包时，可以跳过其他 LFS 大文件。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/hwzhanng/linkbot-greenhouse-assets.git
cd linkbot-greenhouse-assets
git lfs pull --include="source/农业机器人/LinkAgent_Tomato_Greenhouse.blend,robot_assets/LinkBot_Greenhouse_GPU_ContactCandidate_20261203.zip"
export LINKBOT_GREENHOUSE_ARCHIVE="$PWD/robot_assets/LinkBot_Greenhouse_GPU_ContactCandidate_20261203.zip"
```

当前 ZIP 的 SHA-256 为 `15bed247f2512f889acb76959140c29f2dde68e224b6273e733b38c1fe058d66`。现有 RSI 加载器按原始 ZIP 的完整字节校验，请直接使用原包。展开后的 [isaac/LinkBot_Greenhouse](isaac/LinkBot_Greenhouse/) 与包内 364 个文件逐一一致。打开 USD 时保留相对目录，移动单个入口文件会丢失引用。

## 建模和物理范围

- **Blender** 主工程包含 132 株、638 穗和 2,992 个具有独立编号的在株果体。果体、末端果柄和整组萼片是独立对象。植株端果柄按穗合并，2,759 片复叶按整片建模，小叶保留在各自的复叶网格中。详见[对象拆分检查](source/农业机器人/资产物理独立性检查.md)。[建模脚本、原始贴图与分拣前工程](source/农业机器人/.build/)和[渲染预览](source/农业机器人/renders/)一并保留。
- **原始物理工程** 见 [source/physics](source/physics/README.md)。[逐果材料表](source/physics/results/hand_contact/fruit_contacts.csv)覆盖在株果和分拣台的 36 颗果，共 3,028 颗。原始精细接触模型为每颗果配置 26 个碰撞块。果穗受力、断离、果面响应和再接触需要配套 Python 运行时推进，单独打开 USD 只能检查其静态装配和已写入的物理属性。
- **参数依据** 见[物理方法与局限](source/physics/paper/PHYSICS_METHODS.md)、[接触记录](source/physics/results/hand_contact/README.md)和[机器人验收记录](isaac/LinkBot_Greenhouse/ACCEPTANCE.md)。部分参数采用文献数据或工程估算，含机器人 70 kg 配重假设。历史仿真验收不能替代实物标定。
- **当前场景** 从全棚资产按工位装配作业区。采摘包含机器人、固定相机和采收篮，分拣使用 TS-01 的两个停靠位置。[rsi/](rsi/) 保存配置、标定和相关场景装配源码快照，来源提交为 `68be8f2c77ea82f97b6414f2e22d15a684bedf4b`。运行完整订单需要原 RSI 应用及其依赖。这里未打包 Agent、模型密钥、训练服务或本机软件环境。

## 版本和校验

[robot_assets/](robot_assets/) 保存 CPU 验收包、4 版 GPU 温室包和 3 版机器人原包。另有 [Blender 原始交付包](source/农业机器人/LinkAgent_番茄温室资产与预览.zip)。[发布清单](verification/archives.json)记录全部 9 个原包的字节数与摘要。三个早期 GPU 包沿用了 CPU 基础模型的输入清单，其中各有 5 个脚本与该清单不同。已保留原包，各包自身的 SHA256SUMS 均通过，当前 ContactCandidate 包的 21 项输入也全部相符。

| 检查 | 复查方式 |
| --- | --- |
| [资产摘要](verification/SHA256SUMS) | 在仓库根目录运行 `sha256sum -c --quiet verification/SHA256SUMS`。完整压缩包检查使用 Python 3.11+ 的 `python3 tools/verify.py --deep` |
| [Blender 读取结果](verification/blender.json) | 使用 Blender 5.2.1 LTS 运行 `blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tools/check_blender.py` |
| [USD 引用检查](verification/usd.json) | 在含 OpenUSD Python 绑定的环境运行 `python3 tools/check_usd.py`。本次使用 OpenUSD 0.25.5 |
| 仿真版本 | 原始物理工程使用 Isaac Sim 5.1.0 和 Isaac Lab 2.3.2，部分 RTX 回放使用 Isaac Sim 6.0.1。旧版试验记录保留各自的版本与适用范围 |

公开副本省略作者机器上的安装目录、缓存和原始性能日志。[原物理证据清单](verification/physics-evidence.original.sha256)保留历史校验值，[可复核清单](source/physics/paper/evidence.sha256)仅略去其中一份含设备标识的日志。原始发布包保持不变。构建脚本保留制作时的相对路径和工作目录约定，重建请在独立副本中进行。

## 素材来源

机器人组件保留 [linker-sim](isaac/LinkBot_Greenhouse/licenses/linker-sim_ed1b8ea26bb1-LICENSE) 和 [linkerhand-urdf](isaac/LinkBot_Greenhouse/licenses/linkerhand-urdf_0b2a80ff68b0-LICENSE) 的 Apache-2.0 许可文本。天光与地面贴图来自 Poly Haven 的 [Kloofendal 48d Partly Cloudy](https://polyhaven.com/a/kloofendal_48d_partly_cloudy) 与 [Dirt Floor](https://polyhaven.com/a/dirt_floor)，制作记录标为 CC0。物理参数参考资料见[原始文献表](source/physics/paper/physics_sources.bib)。
