# KUAVO 双臂桌面搬运的中转位与路径联合选择

## 阅读顺序

1. 主报告第 4.5、7.2–7.5 节用 3→7 任务展示三维姿态、右臂下沉和抬升修正。图 14 和图 15 是两侧手臂的顺序运动学仿真。
2. 第 8.4、8.5 节给出同一任务的 32 个候选以及总体对照。表 25 的分母为 33,928 个共同通过的有向任务。
3. 第 9.8 节和图 33 比较高度偏好。第 10 章单独检查预留关节限位的效果。两项研究互相独立。
4. 第 11 章用十组额外位置测试转角下降的方向，附录给出字段、单位与分母。
5. 实验数字在 results 目录。图表索引.csv 对照图号、题注和图片名。表格目录中保留按报告顺序导出的全部表格。

## 复算

在解压后的本目录执行下列命令。实验采用 Windows、Python 3.12、NumPy 2.3.5，建议新建独立环境。复跑会写入 results，如需逐文件比较，请先复制一份研究包。

```
python -m pip install numpy==2.3.5
python verify.py
python reproduce.py
```

第一条安装数值依赖。第二条只核对已存的结果，包括两套实现的任务对应关系、每个候选的选择、计数与主要均值。第三条从模型和采集摘要开始依次重算所有数值实验并自动核对。复算不需要 ROS 或机器人，不调用硬件控制服务。

绘图时需 Matplotlib、中文字体和 VTK。三维图需要支持离屏渲染的 OpenGL 环境。全部图已随包附带，查看图片和复算数字均无需运行以下命令。

```
python -m pip install -r requirements.txt
python plots.py
python extended_plots.py
python preference_plot.py
python render.py
```

## 文件与实验

|入口|输入与产物|
|---|---|
|kinematics.py、run.py|按 URDF 顺序进行正逆运动学求解，在两个高度检查 190 个位置|
|relay.py、checks.py|六向评分、四组随机球面方向、28 种双空位组合及备选初值复核|
|flight.py、refine.py|名义直连和三个不同的抬升高度|
|holdout.py|连续开发组 72496 和测试组 168312。每组 400 个位置，结果分别无前缀和带 test_ 前缀|
|advanced.py|两臂模式配对、十个追加组 38001 至 38010、255 种布局及约束扫描|
|reserve.py|固定原有跨臂任务，关节区间各轴收缩 0–10°，重解关键姿态|
|audit_extra.py|每条上方搬运段加密至 401 点，核验最小角距与全程累计转角|
|priority.py|不降低方向分与高度优先两种排序。对 125 mm 期望值单独复核|
|verify.py|从 CSV 和 NPZ 明细复算摘要并保存 verified.json|

## 数字的含义

- 33,930 个原测试任务中 2 个没有满足间隔要求的位置。33,928 个共同任务上，分步、同型、分臂方法的累计转角均值依次为 35.83470、33.78144、33.18809 rad。总降幅 7.39% 用两端均值计算。
- mixed.csv、dense_*.csv 和 preferred_*.csv 的任务明细每行代表一对左、右独占端点，转角与高度对路径反向不变。计有向任务数量时乘 2。test_joint_choice.csv 已逐方向记录。
- mode 为 0、1、2、3 时依次表示双侧直连、双侧抬升、只抬右臂、只抬左臂。H85 是规则网格编号，和随机位置表的第 85 号端点不同。
- 20 mm 位置扰动的 26,607,616 个条件来自 7,424 个任务、28 种空位和 4×32 套偏移。条件复用相同位置与方向，不能按独立物理试验解释。
- 2° 内缩和 125 mm 偏好各自从原配置出发。两种约束没有叠加。
- 结果来自限定模型的运动学仿真。省略接触、工具与工件体积、全身平衡和完整碰撞计算。加密检查不代表实际抓稳、无碰撞或真实节拍。未在该平台复现 SDAR 原文的任务。

## 来源

- data/standing.json 与 data/record.json 是 2026 年 10 月 27 日 KUAVO 4 Pro 已有只读采集和下位机几何记录的节选。原始窗口 2 秒，原始传感器计数 369。仅有首末样本与极值，不含连续搬运轨迹。
- data/biped_v3_arm.urdf 来自 [乐聚 biped_s49](https://github.com/LejuRobotics/kuavo-ros-opensource/tree/main/src/kuavo_assets/models/biped_s49)，文件摘要与实验室下位机几何记录相同。data/meshes 内的 15 个网格来自该公开仓库，摘要保存在 mesh_sha256.txt。许可证在 data/LICENSE-Leju.txt。离线绘图按网格文件名匹配，未改变原 URDF。meshes.py 是独立的来源下载工具，离线复算不会调用它。
- 研究参照为 Zhang、Huang、Yu 的 [ICRA 2026 SDAR 论文](https://duozhangrobotics.github.io/projects/dual-arm-icra-2026/)。论文的同步重排与本报告的顺序中转采用不同实验设置。报告中的百分比改善均针对自行实现的配对对照。
