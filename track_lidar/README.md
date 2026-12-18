# A 线：轮速 + 二维激光的 EKF-SLAM

方法、实验与失败案例见 [`../report/ch5_a_lidar.md`](../report/ch5_a_lidar.md)。
本文件只讲怎么跑、每个文件是什么。

## 跑

在仓库根目录（Windows PowerShell 或 Git Bash 都可以）：

```text
set OPENBLAS_NUM_THREADS=1          # bash: export OPENBLAS_NUM_THREADS=1

py -3 -B -m track_lidar.run_slam --mode ekf --method nn --name E1-ekf-nn
py -3 -B -m track_lidar.run_slam --mode odom --name E1-odom
py -3 -B -m track_lidar.run_slam --mode ekf --method jcbb --name E2-ekf-jcbb
py -3 -B -m track_lidar.run_slam --mode graph --method nn --graph-base ekf --name E1-graph-ekf
py -3 -B -m track_lidar.run_slam --mode graph --method nn --graph-base odom --name E1-graph-odom
py -3 -B -m track_lidar.run_slam --mode ekf --method nn --sensors wheel_odom,lidar_rb,cam_px --name E6-ekf-cam

# 八条一次跑完（约 15 min），顺带写 est_<name>.tum / dump_<name>.npz / summary_<name>.json
bash track_lidar/experiments/rerun_a_all.sh
```

常用开关：`--data data/loop_seed0`（换序列）、`--out track_lidar/est.tum`、
`--sensors wheel_odom,lidar_rb`（默认；E6 用 `wheel_odom,lidar_rb,cam_px`）、
`--quiet` / `--verbose`。
`--mode odom` 只积分轮速；`--mode ekf` 是主线；`--mode graph` 在 EKF 之后跑位姿图回环，
`--graph-base {ekf,odom}` 决定节点初值来自 EKF 位姿还是纯轮速积分位姿。
截断调试在实验脚本里：`diagnose_ideal.py --seconds 60`、`run_e2_jcbb.py --max-time 20`。

主线轨迹在 `est.tum`（对 `data/loop_seed0`、种子 0），1856 行，时间从 0.1 s 起，
每个改变状态的传感器事件一行（见 `../report/ch8_evaluation.md` §8.1 的口径说明）。

## 实验表与图

```text
py -3 -B track_lidar/experiments/collect_table.py        # A/B/C 三张表 → ../log/experiments.csv
py -3 -B -m track_lidar.experiments.make_figures         # → ../report/figures/a_*.png
py -3 -B track_lidar/experiments/nees_table.py           # 逐条 dump 的 NEES 汇总
py -3 -B -m track_lidar.experiments.run_e2_jcbb --max-time 20 --depths 5,8,12
py -3 -B -m track_lidar.experiments.run_e1_graph_sweep   # 回环边权重敏感性
py -3 -B track_lidar/experiments/run_e1_variants.py      # 回环基座 / 门限对照
py -3 -B track_lidar/experiments/diagnose_ideal.py --seconds 60 --window 54.4 55.6
```

`experiments.csv` 是本线的正式实验表（八行，2026-12-19）；
`experiments_before_posegrid.csv` 是轨迹导出口径修正之前的旧记录，只作对照保留。

## 文件

| 文件 | 内容 |
|---|---|
| `config.py` | `LidarSlamConfig`（噪声、门限、JCBB 上限、待确认路标、关键帧、回环、协方差卫生）与 `chi2_quantile` |
| `platform_link.py` | 把 `platform/` 加进 `sys.path` 并转发平台函数 |
| `obs_model.py` | 观测模型：`LidarRangeBearing`、`CameraPlanarPosition`；`validate` / `linearize` / 数值雅可比 / 正定检查与马氏距离 |
| `associator.py` | `NNGateAssociator`、`JCBBAssociator`（分支搜索 + 剪枝 + 上限降级） |
| `ekf_slam.py` | `EkfSlam`：预测、更新、地标增广、待确认路标、关键帧、协方差抬升 |
| `pose_graph.py` | `PoseGraph`：节点先验、里程计边、回环边、LM 优化、坏边剔除 |
| `audit.py` | 评估侧：id 与真值的贪心匹配、匹配后地图误差、NEES 序列、卡方区间 |
| `run_slam.py` | 命令行入口与结果评估 |
| `tests/` | 21 项单元测试（`py -3 -m unittest discover -s track_lidar/tests -t .`） |
| `experiments/` | 上表的实验与出图脚本 |

`dump_<name>.npz` 是每条实验的位姿、协方差、地图与真值（`track_lidar/audit.py` 与
`make_figures.py` 读它，出 NEES 与地图图），`summary_<name>.json` 是该条的统计量与超参数。

## 测试

```text
py -3 -m unittest discover -s track_lidar/tests -t .
```

覆盖：一维 KF 与解析解、地标增广、跨 ±π 新息、Joseph 形式保正定、`compose`/`inverse`、
解析与数值雅可比、关联精度/召回、JCBB 剪枝后的联合马氏距离与逐项直接线性化一致、
位姿图两种基座的节点与里程计边一致、协方差抬升恢复正定。

平台侧的独立复核脚本在 `../tools/verify/`：`check_a_metrics.py`（ATE/RPE 独立重算）、
`check_b_ekf_step.py`（EKF 单步）、`check_a_preintegration.py`（C 的预积分）。
