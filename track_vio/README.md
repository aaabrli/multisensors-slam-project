# C 方向 · 视觉惯性里程计

正式系统使用视觉 BA、100 Hz IMU 预积分、帧间惯性传播和自主检测回环。在全组指定的 `data/loop_seed0` 上，**ATE 为 0.1670 m，1 s RPE 为 0.0096 m**。E4、E5 均使用公共仿真数据。E7（公开对照 NTU VIRAL `eee_03`）未运行：C 的状态是 5 维（`px, py, theta, vx, vy`，`vio_factors.py:9`）、预积分是二维（`preintegration.py:60`），而这条序列的真值有 4.75 m 爬升，平面假设与它冲突；依据见 `report/ch9_ntuviral.md` §9.6。

[第七章报告](../report/ch7_c_vio.md) · [正式轨迹](est.tum) · [运行记录](experiments.csv) · [E4](results/e4.csv) · [E5](results/e5.csv) · [多种子汇总](results/summary.csv)

![共享序列上视觉、惯性及融合轨迹对照](../report/figures/c_e4_trajectories.png)

## 快速复现

从仓库根目录用 PowerShell 运行。需要 `platform/`、`data/loop_seed0/` 和 `data/loop_seed0_ideal/`。视觉前端、BA 和回环检测器来自 [B 的 PR #1](https://github.com/aaabrli/multisensors-slam-project/pull/1)。已包含 `track_visual/` 的集成版本可直接跳到下一步。单独克隆 C 分支时先取出该目录。

```powershell
if (!(Test-Path track_visual)) {
    git fetch https://github.com/aaabrli/multisensors-slam-project.git refs/pull/1/head
    if ($LASTEXITCODE -eq 0) { git restore --source=FETCH_HEAD --worktree -- track_visual }
}
```

本次使用 Python 3.11.18、NumPy 2.4.6 和 Matplotlib。下列命令使用已安装项目依赖的 `sensor` 环境。

```powershell
conda activate sensor
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m unittest discover -s track_vio/tests
python -B -m track_vio.run_experiments --no-log
```

默认运行种子 0 的 E4 七组和 E5 六组，更新 `est.tum`、两张结果表和四张报告配图。程序检查 E4 正式轨迹和 E5 原始 100 Hz 轨迹逐帧一致。`--no-log` 可避免重复追加运行记录。

| 目的 | 在仓库根目录运行 |
| --- | --- |
| 仅运行正式 VIO | `python -B -m track_vio.tight_coupled --no-log` |
| 重跑多种子和补充回环对照 | `python -B -m track_vio.run_experiments --suite repeats --jobs 4` |
| 重跑 E4、E5 和多种子对照，生成全部九张报告图 | `python -B -m track_vio.run_experiments --suite all --jobs 4 --no-log` |
| 在理想序列上验证 | `python -B -m track_vio.tight_coupled --data data/loop_seed0_ideal --out track_vio/_runs/ideal.tum --plot track_vio/_runs/ideal.png --no-log` |

`--jobs` 为并行进程数。种子 0 读取公共数据，种子 1 至 19 在临时目录生成，保持场景、真值和采样时钟一致。种子 0 至 9 用于 E4、E5，种子 10 至 19 仅比较回环策略。各组先写 TUM，再调用平台 `evaluate`，不做后验对齐。表中跨种子结果为均值 ± 样本标准差。

## 文件说明

| 位置 | 内容 |
| --- | --- |
| [tight_coupled.py](tight_coupled.py)、[dense_vio.py](dense_vio.py) | 主程序、惯性传播和回环策略。默认自主检测，`--fixed-loop` 固定视觉回环，`--no-loop` 输出局部解，`--no-imu` 复现 B 的视觉基线。运行对照时用 `--out` 和 `--plot` 指定独立路径 |
| [event_buffer.py](event_buffer.py)、[preintegration.py](preintegration.py)、[vio_factors.py](vio_factors.py)、[visual_imu_ba.py](visual_imu_ba.py) | 事件排序、预积分、因子和滑窗联合求解 |
| [run_experiments.py](run_experiments.py)、[experiments/](experiments/) | E4、E5、视觉复核、多种子实验和绘图 |
| [results/](results/)、[报告配图](../report/figures/) | 评分表、逐种子记录、核对结果和图表 |
| [tests/](tests/) | 单元测试及端到端回归测试 |

复跑产生的中间轨迹和逐窗记录位于本地 `track_vio/_runs/e4/`、`track_vio/_runs/e5/`。其中 `tight_vio_known_bias_windows.csv` 记录正式轨迹的 61 个融合窗口。多种子实验还会写入本地 `_runs/seed0.npz`，随后可用 `python -B -m track_vio.experiments.plot_repeats` 重绘多种子图。

## 关键帧间的运动估计

每 0.5 s 取一个关键帧，末帧始终保留。每窗最多 15 个关键帧，前移 6 个。保留 B 的视觉相对位姿、像素观测和权重。加入 IMU 后联合优化位姿、速度和路标。初速度沿初始航向给定为 1 m/s。正式配置使用仿真已知零偏，在局部融合轨迹上重新检测回环。

从左端优化状态逐个 IMU 样本积分，在每个相机时刻输出预测位姿。三次函数修正右端位置和速度差，航向沿最短弧修正。该步骤需要右端优化状态，属于离线平滑。以下帧间对照固定纯视觉回环边，以便只改变中间帧的恢复方式。

| 10 组均值 | ATE (m) | 全帧 RPE (m) | 关键帧对 RPE (m) | 中间帧对 RPE (m) |
| --- | ---: | ---: | ---: | ---: |
| 旧版逐帧 VIO | 0.8311 | 0.0195 | 0.0194 | 0.0195 |
| 新版沿用视觉轨迹修正 | 0.3224 | 0.1010 | 0.0149 | 0.1127 |
| **新版 IMU 传播和端点修正** | **0.3131** | **0.0148** | **0.0149** | **0.0148** |

后两组在每个种子上的 373 个关键帧位姿完全一致。使用 IMU 传播后，中间帧对的 RPE 从 0.1127 m 降至 0.0148 m。正式主线沿用这一传播方法，随后自主检测回环。

[帧间对照图](../report/figures/c_e4_frames.png) · [关键帧核对](results/checks.csv) · [逐次结果](results/e4_runs.csv) · [汇总](results/summary.csv)

## E4 · 视觉与视觉惯性对照

| 组别 | 种子 0 ATE (m) | 种子 0 RPE (m) | 10 组 ATE (m) | 10 组 RPE (m) |
| --- | ---: | ---: | ---: | ---: |
| 视觉里程计 | 5.0681 | 0.2276 | — | — |
| 纯 IMU | 2.9153 | 0.0620 | — | — |
| 视觉局部 BA | 2.2801 | 0.1745 | 3.0774 ± 0.7603 | 0.1763 ± 0.0086 |
| 局部 BA + IMU | 0.2575 | 0.0115 | 0.4862 ± 0.2126 | 0.0141 ± 0.0025 |
| 视觉 BA + 回环 | 1.7312 | 0.1732 | 1.1662 ± 0.4044 | 0.1753 ± 0.0089 |
| VIO + 固定回环 | 0.5746 | 0.0140 | 0.3131 ± 0.1296 | 0.0148 ± 0.0024 |
| **VIO + 自主检测回环** | **0.1670** | **0.0096** | **0.2487 ± 0.0895** | **0.0133 ± 0.0022** |

关闭 IMU 后，B 的局部和带回环两条基线在 10 个种子上均逐帧复现。端到端比较中，两组用同一检测器，各自生成回环边。相比 B，正式主线的平均 ATE 和 RPE 分别降低 **78.7% 和 92.4%**。另将两组迭代上限都设为 50 次并固定视觉回环边，两项降幅为 73.1% 和 91.5%。

[视觉基线核对](results/checks.csv) · [种子 0 表](results/e4.csv) · [配对图](../report/figures/c_e4_paired.png) · [局部和回环误差](../report/figures/c_e4_ba_errors.png) · [轨迹](../report/figures/c_e4_trajectories.png) · [位置误差](../report/figures/c_e4_position_errors.png)

### 回环策略对照

| VIO 回环策略 | 种子 0–9 ATE / RPE (m) | 种子 10–19 ATE / RPE (m) | 全部 20 组 ATE / RPE (m) |
| --- | ---: | ---: | ---: |
| 无回环 | 0.4862 / 0.0141 | 0.4361 / 0.0146 | 0.4611 / 0.0144 |
| 固定视觉回环 | 0.3131 / 0.0148 | 0.3551 / 0.0164 | 0.3341 / 0.0156 |
| **自主检测回环** | **0.2487 / 0.0133** | **0.2598 / 0.0139** | **0.2543 / 0.0136** |

三种策略共享每个种子的同一条局部融合轨迹。种子 0 上，固定的 6 条视觉回环让 ATE 上升，自主检测得到的 5 条边让 ATE 下降。20 组中，自主检测在 18 组上优于无回环，在 13 组上优于固定回环，均按 ATE 比较。

[三组对照图](../report/figures/c_e4_loops.png) · [20 组逐次记录](results/e4_runs.csv) · [正式轨迹](est.tum)

## E5 · 频率与零偏敏感性

相机保持 10 Hz，预积分和中间帧传播均使用对应频率的样本。后 3 组在 100 Hz IMU 上注入陀螺仪零偏 0.01 rad/s 和加速度计零偏 (0.05, −0.03) m/s²。估计组用整段视觉 BA 与回环轨迹离线标定常值零偏。

| IMU 条件 | 种子 0 ATE (m) | 种子 0 RPE (m) | 10 组 ATE (m) | 10 组 RPE (m) |
| --- | ---: | ---: | ---: | ---: |
| 100 Hz | 0.1670 | 0.0096 | 0.2487 ± 0.0895 | 0.0133 ± 0.0022 |
| 50 Hz | 0.2093 | 0.0122 | 0.2772 ± 0.0841 | 0.0147 ± 0.0030 |
| 20 Hz | 0.2927 | 0.0203 | 0.2931 ± 0.0954 | 0.0206 ± 0.0022 |
| 注入后不补偿 | 18.6524 | 0.4713 | 18.9129 ± 0.9092 | 0.4787 ± 0.0066 |
| 已知零偏 | 0.1763 | 0.0096 | 0.2558 ± 0.0950 | 0.0133 ± 0.0022 |
| 离线估计零偏 | 0.2444 | 0.0175 | 0.9018 ± 0.7842 | 0.0572 ± 0.0485 |

每种条件都从自己的局部解重新检测回环。100 Hz 的两项平均误差最低。未补偿组全部 10 次都未检出回环，保留漂移轨迹。已知零偏补偿后，回环前的最大位置差小于 $10^{-12}$ m。回环候选的排序对浮点误差敏感，种子 0 上补偿组与原始组分别选出 6 条和 5 条边，最终 ATE 相差 9.3 mm。

[零偏补偿逐帧核对](results/checks.csv) · [种子 0 表](results/e5.csv) · [频率与零偏](../report/figures/c_e5_sensitivity.png) · [位置误差](../report/figures/c_e5_position_errors.png) · [逐次结果](results/e5_runs.csv) · [汇总](results/summary.csv) · [多种子图](../report/figures/c_e5_repeats.png)

## 复核数据

- [逐种子检查](results/checks.csv)中，`visual_local_*` 和 `visual_loop_*` 是关闭 IMU 后与 B 的逐帧差异，`max_xy_m` 和 `max_yaw_rad` 是两种帧间恢复方式的关键帧差异。`local_max_*` 和 `final_max_*` 分别比较已知零偏补偿与原始 100 Hz 在回环前后的结果。
- [E4 逐次结果](results/e4_runs.csv)中，`ba_on`、`loop_on`、`loop_redetect` 分别是无回环、固定回环和自主检测的 VIO。`off50` 和 `on7` 用于相同迭代上限对照。`legacy` 和 `interpolated` 用于帧间恢复实验。
- [E5 逐次结果](results/e5_runs.csv)中的 `local_ate` 和 `local_rpe` 为回环前的误差，`loop_edges` 为实际选中的回环边数。
- [视觉 BA 交叉复核](results/ba_check.csv)单独使用 SciPy。运行 `python -B track_vio/experiments/check_ba_scipy.py`，可用 `--sensor-python` 指定运行视觉前端的 Python 路径。
