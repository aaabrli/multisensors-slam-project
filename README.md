# Multisensor SLAM Project

三人共用一套仿真与评估，各自按一种传感器写估计器：激光 / 视觉 / 视觉惯性。

- 共享层：`platform/slam_platform/`（仿真、TUM、ATE/RPE）
- 估计器：`track_lidar/` · `track_visual/` · `track_vio/` · `track_fusion/`（自行建立，勿改平台接口）
- 主数据：仓库已内置 `data/loop_seed0`，克隆即可跑

<p align="center">
  <img src="data/demo_gui_window.webp" alt="GUI 预览" width="720">
</p>

## 路标布局与建图精度

[双圈和 E8 的八种布局对照报告](report/layout_study/README.md) · [160 次运行的分组汇总](report/layout_study/metrics.csv) · [可见性时序图](report/layout_study/visibility.png)

双圈固定 24 个路标，E8 固定 15 个路标。每种布局重复 10 次。报告列出原始坐标、地图误差与轨迹误差，并提供复现实验的命令。

### E8 网格间距实验

[实验报告、地图和 40 次运行结果](report/e8_landmarks/README.md)

在根目录执行 `python app_gui.py --data data/semi_viral_eee03` 可看到完整轨迹范围和带编号的路标。原双圈的边界保持不变。

用以下命令复现实验和两张对照图。默认输出到 `report/e8_landmarks/`。先运行第一条命令生成 CSV，再运行第二条绘图。可用 `--seeds 1` 快速检查一组噪声，或给两条命令加同一个 `--out` 目录以保留原结果。绘图需安装微软雅黑或 Noto Sans CJK SC 等中文字体。

```powershell
python -m track_visual.landmark_study --seeds 10
python -m track_visual.plot_landmarks
python -m unittest track_visual.test_landmark_study
```

实验固定 E8 路线及路标数量，改变网格间距，分别测量 B 线的路标位置误差与轨迹误差。地图按参考路标等权计分，关联标签只供事后评估。

## 分工

| 角色 | 目录 | 传感器 | 主线 | 扩展 |
|---|---|---|---|---|
| A | `track_lidar/` | 轮速 + 2D 激光 | EKF-SLAM | JCBB + 回环 |
| B | `track_visual/` | 单目相机 | 前端 + 局部 BA | BA + 位姿图回环 |
| C | `track_vio/` | IMU + 相机 | 预积分 + 紧耦合 | 纯视觉 vs VIO 对照 |
| 融合 | `track_fusion/` | 轮速 / IMU / 激光 / 相机（可开关） | 二维 EKF-SLAM | P1 传感器边际增益矩阵 |

细则：[docs/00](docs/00_SLAM大作业_总体方案与分工.md) · [docs/03 任务书](docs/03_SLAM大作业_任务书.md)

## 结果（`data/loop_seed0`，种子 0，平台 `evaluate`）

| 方向 | 方法 | ATE [m] | RPE [m] | 章节 |
|---|---|---|---|---|
| A | 轮速 + 2D 激光 EKF-SLAM | 0.022446 | 0.014975 | [ch5](report/ch5_a_lidar.md) |
| B | 单目 + 局部 BA + 位姿图回环 | 1.731220 | 0.173194 | [ch6](report/ch6_b_visual.md) |
| C | 相机 + IMU 紧耦合（自主回环） | 0.166965 | 0.009616 | [ch7](report/ch7_c_vio.md) |
| 融合 | 多传感器组合（P1，10 组 × 3 种子，最好一组） | 0.0389 | 0.0121 | [ch8 §8.6](report/ch8_evaluation.md) |

三人同一套数据、同一个评估函数的总表与消融、独立交叉复核、已知偏差见
[ch8 统一评估](report/ch8_evaluation.md)。原始数字：各线 `track_*/experiments.csv`，
汇总 `log/experiments.csv`。

## 快速开始

需要 **Python 3.11**。在仓库根目录：

```text
py -3 -m pip install -r requirements.txt
cd platform
py -3 -m unittest test_platform
```

（只装 `numpy`、`matplotlib` 即可跑三条线；`scipy` 只有 C 的
`track_vio/experiments/check_ba_scipy.py` 需要，没装时那条对照跑不了。）

测试通过后，看路标与真值轨迹：

```text
cd ..
py -3 app_gui.py
py -3 app_gui.py --data data/loop_seed0
```

跑三个方向的完整流程（在仓库根目录，先 `export OPENBLAS_NUM_THREADS=1`）：

```text
bash track_lidar/experiments/rerun_a_all.sh      # A：八条实验（约 15 min）
py -3 -B -m track_lidar.run_slam --mode ekf --method nn --name E1-ekf-nn
py -3 -B -m track_visual.run_experiments         # B
py -3 -B -m track_vio.run_experiments --no-log   # C
py -3 -B track_lidar/experiments/collect_table.py    # → log/experiments.csv
py -3 -B -m track_lidar.experiments.make_figures     # → report/figures/a_*.png
py -3 -B tools/verify/check_a_metrics.py         # 独立复核
py -3 -B tools/verify/check_b_ekf_step.py
py -3 -B tools/verify/check_a_preintegration.py
```

`track_visual/` 与 `track_vio/` 各自的运行说明见它们的 README。

写估计器时，先读 [docs/接口文档.md](docs/接口文档.md) 第 0 节（导入路径、读哪些 `sensor_id`、如何写 TUM / 评估）。骨架示例也在那里。

**轨迹导出口径**：B、C 的 `est.tum` 是固定 10 Hz（1857 行），A 的导出时刻是每个改变状态的
传感器事件时刻（轮速 10 Hz 与激光 5 Hz 的并集，1856 行）。三条线都与 100 Hz 连续真值比较，
都带 ≤0.05 s 的保持滞后（A 更小）；比较前先对齐这一点。

无噪声对照（运动学核对）：`data/loop_seed0_ideal`。  
只有平台规格变更时才重生成共用数据：

```text
py -3 scripts/regenerate_shared_data.py
```

## 文档

| 文件 | 内容 |
|---|---|
| [docs/接口文档.md](docs/接口文档.md) | **用法**：导入、读数据、写 TUM、评估 |
| [docs/00_SLAM大作业_总体方案与分工.md](docs/00_SLAM大作业_总体方案与分工.md) | 架构、三人职责、统一约定 |
| [docs/03_SLAM大作业_任务书.md](docs/03_SLAM大作业_任务书.md) | 每人主线 / 扩展 / 实验谁主导 |
| [docs/07_公开数据集选型与计划调整.md](docs/07_公开数据集选型与计划调整.md) | 仿真 + NTU VIRAL `eee_03` |
| [docs/02_SLAM大作业_接口与验收契约.md](docs/02_SLAM大作业_接口与验收契约.md) | 估计器侧协议草案 |
| [report/ch5_a_lidar.md](report/ch5_a_lidar.md) | A：方法、E1/E2/E3/E6、失败案例 |
| [report/ch6_b_visual.md](report/ch6_b_visual.md) | B：视觉前端、BA、回环 |
| [report/ch7_c_vio.md](report/ch7_c_vio.md) | C：预积分、紧耦合、回环策略 |
| [report/ch8_evaluation.md](report/ch8_evaluation.md) | 统一评估、三人总表、交叉复核、传感器边际增益矩阵 |
| [report/slides/report.pdf](report/slides/report.pdf) | 汇报版幻灯片：共用仿真平台、四条线在仿真与数据集上的表现 |
| [data/README.md](data/README.md) | 共用数据目录说明 |

## 目录

```text
SLAM_Project/
  README.md
  requirements.txt     numpy、matplotlib
  app_gui.py           Tkinter + matplotlib 可视化
  LICENSE
  docs/                分工与用法
  platform/            仿真、轨迹读写、ATE/RPE、单测
  data/
    loop_seed0/        主仿真（有噪声）
    loop_seed0_ideal/  无噪声对照
    ntu_viral/         公开对照说明（免登录镜像，本机下载）
    semi_viral_eee03/  半仿真序列（真实轨迹 + 平台模型传感器）
  scripts/             重生成仿真 / 公开数据真值转 TUM
  track_lidar/         A：EKF-SLAM、JCBB、位姿图回环、实验脚本
  track_visual/        B：视觉前端、局部 BA、位姿图回环
  track_vio/           C：预积分、紧耦合 VIO、回环策略
  track_fusion/        融合：可开关的多传感器 EKF、P1 边际增益矩阵
  report/              章节（ch5–ch9）与 figures/
  log/                 三人汇总 experiments.csv
  tools/verify/        独立交叉复核脚本
```

## 数据集

| 用途 | 路径 | Git |
|---|---|---|
| 主数据 / 三人总表 | `data/loop_seed0` | 已纳入 |
| 无噪声对照 | `data/loop_seed0_ideal` | 已纳入 |
| 公开对照（可选） | `data/ntu_viral/eee_03` | **不**纳入；本机下载（约 2.05 GB） |
| 半仿真 | `data/semi_viral_eee03` 与 `_ideal` | 已纳入 |
| 半仿真对照序列 | `data/semi_viral_eee03_imuax`、`_depth*` | **不**纳入；脚本再生成 |
| 融合逐组合轨迹 | `track_fusion/runs/` | **不**纳入；`combinations --dump-dir` 再生成 |

三人比误差时读同一份 `loop_seed0`，不要各自再生成一份。  
公开对照是 NTU VIRAL `eee_03`：**A 线已出数字（1507 帧，对齐后 ATE 2.363 m、1 s 位移 RPE 0.158 m），B/C 的平面假设在这条三维序列上不适用**，见 [report/ch9_ntuviral.md](report/ch9_ntuviral.md)。下载与目录约定见 [docs/07](docs/07_公开数据集选型与计划调整.md) 与 [data/ntu_viral/README.md](data/ntu_viral/README.md)。

另外有一条半仿真对照（E8）：轨迹取自 `eee_03` 的 Leica 真值，传感器事件由平台模型生成，三条线都能跑。A 0.021095 m、B 1.085863 m、C 0.123901 m。序列与解释见 [data/semi_viral_eee03/README.md](data/semi_viral_eee03/README.md) 与 [report/ch9_ntuviral.md](report/ch9_ntuviral.md) 第 9.7 节。

还有一条融合线（P1 传感器边际增益）：`track_fusion/` 把轮速、IMU、激光、相机当可开关模块放进同一个二维 EKF，10 组组合 × 3 个种子。平台序列上最好的组合是「轮速 + IMU + 激光」0.0389 m；**激光与相机同时用反而比各自单独用差**（0.0450 / 0.1262 → 0.1589 m），因为相机的深度来自地面平面模型。半仿真序列重跑之后，10 组都能跑，最好的是「IMU + 激光」0.0240 m，四传感器全开 0.0398 m。表格见 [report/ch8_evaluation.md](report/ch8_evaluation.md) 第 8.6 节与 [track_fusion/README.md](track_fusion/README.md)。

## 约定（摘要）

- 角度：`wrap_angle` → `(-π, π]`，`±π` 一律写成 `+π`
- 轨迹：TUM 八列；平面 `tz=0`，`qw ≥ 0`
- 评估：`slam_platform.evaluate`（仿真世界系，不做轨迹对齐）
- 实验记录：各线 `track_*/experiments.csv`（`append_experiment`）

## License

[MIT](LICENSE)
