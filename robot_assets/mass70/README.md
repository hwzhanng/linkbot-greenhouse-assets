# LinkBot 固定工位的 70 kg 整机质量假设

在 Isaac Sim 中打开同目录的 [standalone.usda](standalone.usda)，或用本目录的 [robot.py](robot.py) 将 [机器人](LinkBot_Tomato.usdc) 引入 Isaac Lab。独立文件使用米、千克、Z 向上，手臂、灵巧手、果实与接触材料沿用此前验收的配置。

## 来源和质量归属

原组合 URDF 的 `base_link` 同时承载下部底盘、中央立柱与肩部安装结构。文件赋值 10.80671 kg，原整机仿真回读 24.35235 kg。STL 整件约 570 × 570 × 1326 mm，存在未闭合部分。按连通的 CAD 面辨认出 550 × 550 mm 的底部平台、其下框架及 90 × 60 × 1100 mm 的中央立柱。[固定版本 URDF](https://github.com/hwzhanng/linkagent/tree/be70bb422e9b6587c41fd0f3ed64cba85c5f9f39/botSDK/urdf/02_project_derived/ros2_packages/linkbot_bimanual_sdk_description)

操作方根据实物结构估计整机约 70 kg。模拟将该值用作假设，保留原始基座的质量、质心与惯量贡献，再把 45.648 kg 附加质量按 75% 和 25% 分布于底部平台/框架（34.236 kg）和中央立柱（11.412 kg）。新增量采用各结构包围范围内的均布等效质量，合并时用平行轴定理计算完整转动惯量。75/25 和内部密度分布由建模者选定，材料牌号、壁厚、实机分件质量和真实重心仍待测量。厂家另列的 60 kg 选配差速底盘属于 Linker Humanoid V2，其规格不能确认本台 LKLS73 安装总成的质量。[厂家产品规格](https://www.linkerbot.cn/details/LinkerHumanoid/)

| 质量与重心 | 原配置 | 70 kg 假设 |
|---|---:|---:|
| Isaac 回读整机 kg | 24.3524 | 70.0000 |
| Isaac 回读基座总成 kg | 10.8067 | 56.4544 |
| 其余连杆、腕部及双手合计 kg | 13.5456 | 13.5456 |
| 模型初始姿态整机质心距展示地面 m | 0.8660 | 0.4785 |

独立保存初始和末步的原生张量。对全部连杆核对了质量、局部质心和完整惯量。相同的 70 kg 配合不同内部配重会给出不同重心；附加质量分给底部的比例分别为 60%、75%、90% 时，基座总成质心的局部 z 分别为 -0.821, -0.886, -0.950 m，原点在根连杆坐标系。[分配与敏感性计算](mass_model.json) · [完整 USD 内容差异核对](scope_check.json)

## 固定基座验收

Isaac Lab 2.3.2、Isaac Sim 5.1、CPU PhysX TGS，960 Hz。两个配置使用各自可独立打开的米制场景，均为 69 个刚体、66 个自由度、46 个主动通道。在相同的 256 个物理步中施加相同的关节目标，右肘向 +0.10 rad 移动。第 96–191 步在右腕施加向下 10 N 的外力。两版末步右肘分别为 0.0969386 和 0.0969386 rad。全部转动关节最大轨迹差 2.9e-07 rad，腕部反力分量最大差 0.00014 N。基座通过固定关节连接世界。该验收适用于固定工位的手臂和手部开发。底盘自由运动、轮地摩擦、地面载荷分配和倾覆稳定性均需另行建模和验证。[配对试验](checks.json)

## 遮挡番茄实跑

在 R02-P03 工位对同一颗红熟果 R02-P03/T02.02，沿用相同的存档 RGB-D、初始选果像素及触觉更新算法。两个频率相同的闭环试次各执行 5,568 个原生物理步，工作区包含整株 27 颗在株果。此处比较同一任务下的实际结果；全棚短测和历史采摘视频各自保留原质量配置的身份。

| 配置 | 目标断离时刻 | 单连杆目标峰值 N | 目标累计法向冲量 N·s | 接触槽/地面 | 持果退出 |
|---|---|---:|---:|---|---|
| 原配置 | 3.617 s | 11.85 | 19.07 | Bent_sheet_001、Soil_surface | 否 |
| 70 kg 配置 | 3.414 s | 13.68 | 9.36 | Coir___uneven_bed_002、Bent_sheet_001、Soil_surface | 否 |

每个版本仅此一次闭环试次。接触和反馈对步长及微小数值差异敏感，试次间的抓取结局无法单独辨识底盘质量效应，也不足以估计成功率。果实夹压曲线、指皮摩擦和果柄断离的实物预测精度仍未知。[70 kg 试次逐步接触记录](greenhouse/crop960_contacts.csv) · [隐含物理参数审计](HIDDEN_PARAMETERS.md)

## 复现

将本目录置于既有完整复现包的 `robot_assets/mass70`。使用项目 USD 环境运行 `build_mass.py` 可由旧版和固定提交的 STL 重新分配质量。在各自的 Isaac Lab 环境中执行 `check_mount.py --headless --asset-dir . --output native_mass70.json` 复现固定台架。完整温室试次从本目录执行下列命令。

```bash
export LINKBOT_ASSET="$PWD/LinkBot_Tomato.usdc"
export LINKBOT_RESULTS="$PWD/greenhouse"
export LINKBOT_APPROACH=cradle LINKBOT_TACTILE_CENTER=1
../dynamic/run.sh crop --hz 960
```
