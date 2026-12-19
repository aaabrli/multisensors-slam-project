# 第 8 章 统一评估：三人同一套数据、同一个评估函数

本章把 A（轮速 + 二维激光 EKF-SLAM）、B（单目视觉）、C（相机 + IMU 紧耦合）三条线的结果
放在同一张表里，并给出独立复核与已知偏差。三章的细节分别见
`report/ch5_a_lidar.md`、`report/ch6_b_visual.md`、`report/ch7_c_vio.md`。

## 8.1 统一口径

- **数据。** 三条线都用 `data/loop_seed0`（主数据，含噪声，种子 0）做主线，用
  `data/loop_seed0_ideal`（无噪声对照）做回归。公开数据（NTU VIRAL `eee_03`）单独一张对照表（第 9 章），不进仿真总表。
- **评估函数。** 都用平台的 `evaluate_poses` / `evaluate`（世界系直接比较，不做轨迹
  对齐）：ATE 是位置差均方根，RPE 是 1 s 间隔的机体位移差均方根（时间容差 0.05 s）。
  地图误差只在估计路标与真值路标行序一致时才有意义，B、C 与 A 的 JCBB 行都在备注里写明
  口径，未匹配的路标不计入。
- **轨迹导出口径（重要）。** B、C 的 `est.tum` 是固定的 10 Hz（1857 行，间隔恰好 0.1 s）；
  A 的导出时刻是“每个改变状态的传感器事件时刻”（轮速 10 Hz 与激光 5 Hz 的并集，
  1856 行，从 0.1 s 起，平均间隔 ≤0.1 s）。三条线都在 10 Hz 附近与 100 Hz 连续真值比较，
  因此都带一个 ≤0.05 s 的保持滞后（A 更小）。这一项在早期污染过 A 的所有数字：
  按“每个事件时间都记一行”（含 100 Hz IMU 时间，18560 行）导出的轨迹，在无噪声序列上
  也会给出 0.053 m 的 ATE。修正前后的对照与影响写在 ch5 §5.7。
- **各自的正式主线。** A：轮速 + 激光的 EKF-SLAM（NN 关联）；B：单目前端 + 局部 BA +
  位姿图回环；C：视觉 BA + 100 Hz 预积分 + 帧间惯性传播 + 自主检测回环。
- **实验表。** 三人各自的表在 `track_lidar/experiments.csv`、`track_visual/experiments.csv`、
  `track_vio/experiments.csv`，汇总表 `log/experiments.csv` 由
  `track_lidar/experiments/collect_table.py` 生成（同一张表内同名实验保留最后一行）。

## 8.2 主结果（`data/loop_seed0`，种子 0）

| 方向 | 方法 | ATE [m] | RPE [m] | 地图误差 [m] | 备注 |
|---|---|---|---|---|---|
| A | 轮速 + 激光 EKF-SLAM（NN） | 0.022446 | 0.014975 | 0.021411 | 40 个路标，运行时 42.0 s |
| B | 单目 + 局部 BA + 位姿图回环 | 1.731220 | 0.173194 | – | 运行时 4.35 s |
| C | 相机 + IMU 紧耦合（自主回环） | 0.166965 | 0.009616 | – | 运行时 8.43 s |

A 比 B 的 ATE 低 98.7%、比 C 低 86.6%。这张表只能说明“在这条仿真序列上，激光测距测角
比单目像素更适合这个场景”，不能说明“激光 SLAM 一定更好”：仿真里的激光每帧直接给出
每个可见路标的距离与方位（是路标级量测，不是整帧点云），而单目只有 640×480 像素。

### A 线消融（ch5 §5.2–5.6）

| 变体 | ATE [m] | RPE [m] | 地图误差 [m] |
|---|---|---|---|
| 纯轮速积分 | 0.764857 | 0.015999 | – |
| EKF-SLAM（NN，无回环） | 0.022446 | 0.014975 | 0.021411 |
| 联合相容关联（JCBB，上限 5） | 0.052499 | 0.016973 | 0.062570 |
| EKF 基座 + 位姿图回环 | 0.031407 | 0.032103 | 0.021411 |
| 纯里程计基座 + 位姿图回环 | 0.289715 | 0.020859 | 0.021411 |
| 轮速 + 激光 + 相机伪测量 | 0.474463 | 0.019565 | 0.399185 |

### B 线消融（ch6）

| 变体 | loop_seed0 ATE [m] | RPE [m] | loop_seed0_ideal ATE [m] | RPE [m] |
|---|---|---|---|---|
| 视觉里程计 | 5.06808 | 0.227625 | 2.85469 | 0.0209395 |
| 局部 BA | 2.28012 | 0.174538 | 1.87830 | 0.0165299 |
| BA + 位姿图回环 | 1.73122 | 0.173194 | 0.533292 | 0.0170469 |

B 的回环在无噪声序列上把 ATE 降到 0.533 m，但在有噪声序列上 RPE 从 0.17454 变成
0.17319（只降 0.8%），并且在无噪声序列上 RPE 反而从 0.01653 升到 0.01705：回环边对
相邻帧的短期一致性没有帮助。

### C 线消融（ch7）

| 变体 | ATE [m] | RPE [m] |
|---|---|---|
| 纯 IMU 积分 | 2.91528 | 0.062015 |
| 视觉 BA（无回环） | 2.28012 | 0.174538 |
| 视觉 BA + 回环 | 1.73122 | 0.173194 |
| VIO + 局部 BA（无回环） | 0.257535 | 0.011453 |
| VIO + 固定回环 | 0.574605 | 0.013963 |
| VIO + 自主检测回环（主线） | 0.166965 | 0.009616 |

C 的对照说明两件事：不加惯性时（视觉 BA 2.28 m）与纯 IMU（2.92 m）都不如紧耦合；
固定回环（0.575 m）比自主检测回环（0.167 m）差 3.4 倍——固定回环把错误的对应关系硬塞
进图里，自主检测会拒绝掉。

## 8.3 敏感性实验

- **E5（IMU 频率与零偏，C）**：100 Hz ATE 0.166965 / RPE 0.009616；50 Hz 0.209256 /
  0.012230；20 Hz 0.292713 / 0.020330。注入零偏 `[0.01, 0.05, -0.03]` 且不补偿时
  18.6524 / 0.471302（发散），已知零偏 0.176260 / 0.009596，离线估计零偏 0.244394 /
  0.017505。频率减半、零偏不补偿都会显著变差。
- **E6（传感器组合）**：见下表。A 的合成数据，B/C 的行取自各自的 `experiments.csv`。

| 传感器组合 | 方向 | ATE [m] | RPE [m] |
|---|---|---|---|
| 仅轮速 | A | 0.764857 | 0.015999 |
| 轮速 + 激光 | A | 0.022446 | 0.014975 |
| 轮速 + 激光 + 相机 | A | 0.474463 | 0.019565 |
| 轮速 + 激光 + 回环 | A | 0.031407 | 0.032103 |
| 仅相机 | B | 5.068080 | 0.227625 |
| 相机 + 回环 | B | 1.731220 | 0.173194 |
| 相机 + IMU | C | 0.166965 | 0.009616 |

图：`report/figures/a_e6_sensors.png`。

- **E1 回环边权重（A）**：把回环点噪声从 0.05 m 放到 3.2 m（`loop_sigma_scale` 1 → 64），
  ATE 从 0.031407 单调回到 0.022521（= EKF 的 0.022446 量级）。回环边越硬，越会把节点从
  EKF 解上拉开。

## 8.4 独立交叉复核

四项复核都写成了可独立运行的脚本（A 的三项在 `tools/verify/`，C 提供的那项在
`track_vio/experiments/`），都不依赖被复核的那份实现：

| 脚本 | 复核对象 | 结果 |
|---|---|---|
| `check_a_metrics.py` | 平台 `evaluate_poses`（独立 NumPy 重算 ATE/RPE） | 差 ATE 1.249e-16、RPE 8.327e-17 |
| `check_b_ekf_step.py` | EKF 单步（观测雅可比、信息形式后验、蒙特卡洛、跨 ±π） | 见下 |
| `check_a_preintegration.py` | C 的预积分（常值角速度解析解） | 解析差 2.281e-13，100 Hz 误差 1.275e-06，二阶收敛 |
| `track_vio/experiments/check_ba_scipy.py`（C 提供） | 局部 BA 与 SciPy 最小二乘对照 | **未跑**：本机没有 SciPy（`import scipy` 失败），需要装 SciPy 后复跑 |

`check_b_ekf_step.py` 的三条独立路径：观测函数与雅可比对平台的 `range_bearing` 做数值
微分（与解析雅可比差 6.306e-10）；后验改用信息形式 `(P⁻¹ + Hᵀ R⁻¹ H)⁻¹` 与
`K = P_post Hᵀ R⁻¹`，与估计器的 Joseph 形式状态差 7.086e-11、协方差差 2.548e-11；
蒙特卡洛（60 万样本、有效 412798）与卡尔曼解均值差 3.809e-4；距离-方位观测下先验
σ 从 0.05 m 放到 0.40 m，差距从 6.196e-4 增到 4.188e-3，即差值随线性化误差增大而非
代数错误；跨 ±π 的方位新息（未折角 -6.2132 rad）折角后 0.069997 rad，与平台口径差 0.0。

**评估器本身没有被复核的部分**：本机没有 `evo`，因此“A/B 联合 evo 对照”这一项没有做，
ATE/RPE 的独立复核用上面第一个脚本（独立 NumPy 实现）代替。

## 8.5 跨线已知偏差与失败案例

1. **采样口径**（8.1）：B、C 是 10 Hz 固定网格，A 是事件时刻；三条线都有 ≤0.05 s 的
   保持滞后。比较前必须对齐这一点，否则会得到 0.05 m 级别的假差距。
2. **A 的相机列**：反投影到高度平面的伪测量在掠射角上放大 1 px 噪声，路标数 24 → 115，
   ATE 0.022 m → 0.474 m。这是观测模型适用范围问题，已在 ch5 §5.7 记为失败案例。
3. **A 的 JCBB**：联合相容关联在本序列上没有赢过单门限 NN（ATE 0.0224 → 0.0525、
   地图误差 0.0214 → 0.0626），原因写在 ch5 §5.3（每帧联合配对上限 5 与分支上限降级）。
4. **A 的回环**：在 EKF 已经全局一致的序列上回环没有增益，只在“纯里程计基座”上有效
   （0.765 → 0.290 m）。B 的回环在无噪声序列上有效、在有噪声序列上只改 RPE 0.8%。
5. **C 的固定回环**：比自主检测回环差 3.4 倍，说明回环检测的拒绝逻辑比回环约束本身更重要。
6. **仿真与真实数据的距离**：平台的路标是 24 个固定点，激光量测是路标级的距离-方位，
   没有点云配准、没有数据关联歧义的真实复杂度。三人的结论只在这套仿真上成立，
   公开对照换成 NTU VIRAL `eee_03` 后，实做结果与原计划相反：A 线出定量（体素平面 ICP，
   对齐后 ATE 2.363 m、1 s 位移 RPE 0.158 m），B、C 因其平面假设与序列的 4.75 m 爬升冲突而
   未跑，依据见第 9 章 §9.6。原口径「B/C 定量、A 定性」（docs/07）已按实做结果修订。

## 8.6 传感器边际增益矩阵（P1）

出彩点清单里的 P1 要求把传感器当可开关的模块，跑多组组合、多种子、统一口径评分。本轮把它做成
一条可跑的线（`track_fusion/`）。用平台仿真序列是因为四种传感器的事件只在仿真里同时存在，
真实数据上做不到这一点（见第 9 章 9.6）。

设置：一个二维 EKF-SLAM，状态是 `[px, py, vx, vy, theta]` 加每个路标 2 维；运动源在轮速
（单轮模型、恒定角速度精确弧推进）与 IMU（`track_vio.preintegration` 的二维预积分）之间切换，
IMU 开着时轮速降为「纵向速度」观测；外部观测在激光距离方位与相机像素之间切换，相机观测模型
直接用平台的 `project_pixel`、雅可比用中心差分。路标 id 直接用仿真事件携带的真值 id，所以本节
只回答传感器组合，不回答数据关联（那部分在 8.2 的 E2）。10 组组合 × 3 个种子，统一用
`slam_platform.evaluate_poses` 评分、不做轨迹对齐；seed 0 是三人共用的 `data/loop_seed0`，
seed 1、2 由平台 `generate_sequence` 生成，只有噪声实现不同。

| 组合 | ATE s0 [m] | ATE s1 [m] | ATE s2 [m] | ATE 均值 [m] | RPE 均值 [m] | 地图 RMS [m] |
|---|---|---|---|---|---|---|
| wheel | 0.7667 | 1.5037 | 0.9452 | 1.0719 | 0.0159 | — |
| wheel+lidar | 0.0532 | 0.0444 | 0.0373 | 0.0450 | 0.0146 | 0.0408 |
| wheel+camera | 0.1894 | 0.1050 | 0.0842 | 0.1262 | 0.0225 | 0.1200 |
| wheel+lidar+camera | 0.2357 | 0.1686 | 0.0724 | 0.1589 | 0.0146 | 0.1759 |
| imu+lidar | 0.0373 | 0.0352 | 0.0520 | 0.0415 | 0.0138 | 0.0416 |
| imu+camera | 0.2349 | 0.0983 | 0.0720 | 0.1351 | 0.0310 | 0.1090 |
| imu+lidar+camera | 0.1843 | 0.0945 | 0.1066 | 0.1285 | 0.0124 | 0.1398 |
| wheel+imu+lidar | 0.0362 | 0.0381 | 0.0424 | 0.0389 | 0.0121 | 0.0399 |
| wheel+imu+camera | 0.2323 | 0.0723 | 0.0641 | 0.1229 | 0.0220 | 0.1137 |
| wheel+imu+lidar+camera | 0.1781 | 0.0956 | 0.0948 | 0.1228 | 0.0114 | 0.1331 |

边际增益（同一基准下加上一个传感器后 ATE 的减少量，正值表示有帮助，取三种子均值）：

| 基准 | 加上 | ATE 减少量 [m] | 基准 | 加上 | ATE 减少量 [m] |
|---|---|---|---|---|---|
| wheel | lidar | **+1.0269** | imu+lidar | wheel | +0.0026 |
| wheel | camera | **+0.9457** | imu+lidar | camera | −0.0870 |
| wheel+lidar | imu | +0.0061 | imu+camera | wheel | +0.0122 |
| wheel+lidar | camera | **−0.1139** | imu+camera | lidar | +0.0066 |
| wheel+camera | imu | +0.0033 | imu+lidar+camera | wheel | +0.0057 |
| wheel+camera | lidar | **−0.0327** | wheel+imu+lidar | camera | −0.0839 |
| wheel+lidar+camera | imu | +0.0361 | wheel+imu+camera | lidar | +0.0001 |

四条结论：

1. 激光是最有效的一件：只有轮速时加它，ATE 从 1.0719 m 降到 0.0450 m（+1.03 m）。
2. 相机单独加也有帮助（+0.95 m），但绝对结果差一个量级（0.1262 m 对 0.0450 m）。
3. 两个外部观测互相抵消：wheel+lidar 是 0.0450 m、wheel+camera 是 0.1262 m，两个都加反而到
   0.1589 m —— 加相机是 −0.1139 m，加激光是 −0.0327 m。相机在任何组合里都把 RPE 压低
   （0.0159 → 0.0114），却把地图 RMS 从 0.036–0.062 m 拉到 0.11–0.18 m：相机的深度来自
   地面平面模型，掠射角上放大像素噪声，它给出的位置约束与激光不一致，两者同时使用时地图被
   来回拉扯，局部更紧、全局更差。
4. IMU 在激光够用之后几乎没有增益（+0.0061 m），它买的是 RPE（0.0146 → 0.0121）。

一条限制：全部结论来自平面仿真（机体恒在 z = 0、路标落在一张水平面上）。真实数据上 B、C 与
本线都退化为定性，原因见 9.6 与 9.7。

### 第四个口径：把矩阵搬到半仿真序列上

9.7 那条半仿真序列（真实轨迹 + 平台模型传感器）四种事件都在，融合线可以直接读。平台 IMU 现在按
`(v_k - v_{k-1}) / Δt` 写纵向比力，序列已按这个模型重新生成。融合线的初速与 C 线同一规则：开头约
1 s 的像素累计位移低于 4 px 记 0，否则记 1 m/s。这条序列开头约 6 s 几乎静止，10 组都取到 0。
`data/loop_seed0` 开头就是 1 m/s，同一规则仍取 1.0，平台上 `wheel+lidar` 仍是 0.0532 m。

带噪声序列（`log/fusion_matrix_semi_viral.json`）：

| 组合 | ATE [m] | RPE [m] | 地图 RMS [m] | 最大误差 [m] | 路程比 | 接受/拒绝 |
|---|---|---|---|---|---|---|
| wheel | 0.1776 | 0.0158 | — | 0.4338 | 1.004 | 0/0 |
| wheel+lidar | 0.0260 | 0.0149 | **0.0170** | **0.0550** | 1.003 | 9583/0 |
| wheel+camera | 0.0367 | 0.0174 | 0.0352 | 0.0792 | 1.005 | 5021/0 |
| wheel+lidar+camera | 0.0487 | 0.0137 | 0.0525 | 0.1051 | 1.003 | 14661/0 |
| imu+lidar | **0.0240** | 0.0127 | 0.0205 | 0.1216 | 1.007 | 9583/0 |
| imu+camera | 0.0460 | 0.0212 | 0.0502 | 0.3137 | 1.016 | 5020/0 |
| imu+lidar+camera | 0.0367 | 0.0115 | 0.0470 | 0.1356 | 1.006 | 14659/0 |
| wheel+imu+lidar | 0.0289 | 0.0121 | 0.0245 | 0.0966 | 1.007 | 11090/0 |
| wheel+imu+camera | 0.0455 | 0.0160 | 0.0430 | 0.1371 | 1.008 | 6527/0 |
| wheel+imu+lidar+camera | 0.0398 | **0.0101** | 0.0452 | 0.1188 | 1.005 | 16167/0 |

同一套组合在无噪声半仿真上（`log/fusion_matrix_semi_viral_ideal.json`）全部落到 7 mm 以内：
`wheel+lidar` 与 `wheel+lidar+camera` 都是 0.0004 m，`imu+lidar` 是 0.0012 m，最差的
`wheel+imu+camera` 是 0.0070 m。带噪声时的厘米级误差来自传感器噪声，实现本身在这条变速轨迹上是闭合的。

和三条线比：A 线在同一条带噪声序列上是 0.0211 m，B 是 1.086 m，C 是 0.124 m。融合线最好的
`imu+lidar` 是 0.0240 m，和 A 同一量级。这里的路标 id 直接用仿真真值，A 线自己做最近邻关联，
所以 0.0240 与 0.0211 不能直接比高低。四传感器全开时 RPE 是 0.0101 m，略低于 C 的 0.0109 m；
ATE 是 0.0398 m，低于 C 的 0.124 m，但高于只开 IMU 与激光的 0.0240 m。相机把局部更紧，
全局仍被平面深度拉偏。

边际增益（加上一个传感器后 ATE 的减少量，正值表示有帮助）：

| 基准 | 加上 | ATE 减少量 [m] | 基准 | 加上 | ATE 减少量 [m] |
|---|---|---|---|---|---|
| wheel | lidar | **+0.1516** | imu+lidar | wheel | −0.0049 |
| wheel | camera | **+0.1409** | imu+lidar | camera | −0.0127 |
| wheel+lidar | imu | −0.0030 | imu+camera | wheel | +0.0005 |
| wheel+lidar | camera | **−0.0227** | imu+camera | lidar | +0.0093 |
| wheel+camera | imu | −0.0088 | imu+lidar+camera | wheel | −0.0030 |
| wheel+camera | lidar | −0.0120 | wheel+imu+lidar | camera | −0.0108 |
| wheel+lidar+camera | imu | +0.0089 | wheel+imu+camera | lidar | +0.0057 |

四条读法：

1. 只有轮速时，激光和相机都把 ATE 从 0.1776 m 拉到 0.03 m 附近。这条序列上轮速里程计本身只有
   0.18 m，外部观测的绝对增益小于平台序列上的 1 m 量级。
2. 激光仍然比相机稳。`wheel+lidar` 地图 0.0170 m、最大误差 0.0550 m；`imu+camera` 最大误差
   0.3137 m，起步附近有一次跳变，之后回到 0.05 m 上下。
3. 激光已经在用时，再加相机仍然变差：`wheel+lidar` 0.0260 → `wheel+lidar+camera` 0.0487，
   `imu+lidar` 0.0240 → `imu+lidar+camera` 0.0367。相机继续压低 RPE（四传感器全开是 0.0101），
   地图 RMS 则从 0.017–0.025 m 升到 0.043–0.053 m。机制与平台序列相同：相机深度来自地面平面。
4. IMU 现在可以当运动源。`imu+lidar` 0.0240 m 是这张表里最低的 ATE，比 `wheel+lidar` 低 0.0019 m。
   激光已经够用时再加 IMU，增益只有毫米级，有时还略差（`wheel+lidar` 加 IMU 是 −0.0030 m）。

![半仿真融合：修正前后与无噪声的 ATE](figures/fusion_semi_ate.png)

![半仿真融合：代表组合的水平投影](figures/fusion_semi_trajectories.png)

![半仿真融合：位置误差与累计路径](figures/fusion_semi_errors.png)

![半仿真融合：边际增益](figures/fusion_semi_margins.png)

轨迹上四组代表组合都贴住真值，估计路程 122.3–122.8 m，对真值 121.9 m 是 1.003–1.016 倍。
`imu+camera` 的误差曲线在起步处冲到 0.31 m，随后回到其余组合附近；其余三组整段都在 0.10 m 以内。

修正前，同一套代码在旧序列上的结果是另一回事。当时平台 IMU 纵向比力恒为 0，六个以 IMU 作运动源的
组合崩到 22.6–67.8 m，`imu+lidar` 只接受 646 次更新、拒绝 8937 次。轮速系四组当时已经是
0.0260–0.0487 m，与这次重跑相同，因为它们不读 IMU 的纵向分量。旧序列上把初速取 0 或 1，
`imu+lidar` 都是 67.7924 m：崩溃由缺失的纵向比力主导。平台序列是 1 m/s 匀速，这个缺口当时没有暴露。

复现：

```text
py -3 -B -m track_fusion.experiments.combinations --seeds 0,1,2
py -3 -B -m track_fusion.experiments.combinations --data data/semi_viral_eee03 --label P1semi \
    --out log/fusion_matrix_semi_viral.json --markdown log/fusion_matrix_semi_viral.md \
    --dump-dir track_fusion/runs/semi_viral_eee03
py -3 -B -m track_fusion.experiments.combinations --data data/semi_viral_eee03_ideal --label P1semi-ideal \
    --out log/fusion_matrix_semi_viral_ideal.json --markdown log/fusion_matrix_semi_viral_ideal.md \
    --dump-dir track_fusion/runs/semi_viral_eee03_ideal
py -3 -B scripts/make_figures_fusion.py
```

结果同时写 `log/fusion_matrix.json`、`log/fusion_matrix.md`，并按 `P1-<组合>-s<种子>` 追加到
`log/experiments.csv`（半仿真口径的行名是 `P1semi-<组合>-s0` 与 `P1semi-ideal-<组合>-s0`）。

### 第五个口径：C 线在半仿真序列上的初速度与纵向比力

下面这张表是修正前的对照，序列和代码都还是当时的口径。之后平台 IMU 改为写入纵向比力，C 改为按开头像素位移判断初速；当前 E8 的 C 线 ATE 是 0.124 m，见第 9.7 节。

上面的矩阵是融合线的口径。C 线没有轮速，它的初速度由实现写死为 1 m/s，纵向比力同样来自平台那份
纵向恒为 0 的 IMU，所以这两件事要在 C 线上单独量一遍。生成器为此加了两个开关：`--imu-longitudinal-accel`
把真值的 `dv/dt` 写进 IMU 的 x 向比力，`--layout eee03` 用 15 个路标、spacing 8 m、距离 2.5--10 m 的
布局，与存档序列的几何一致。处理序列 `data/semi_viral_eee03_imuax` 与原序列**逐位相同**（GT、路标、
相机像素、激光、轮速、时间戳的全部数据都是 0 差），只差 IMU 的第 4 个分量，且补上的值等于真值的
`(v[k]-v[k-1])/DT`（与生成器自己的 `v_step` 最大差 1.1e-16，中位 0.1279、最大 1.7674 m/s²）。
五组对照（`log/vio_imu_matrix.md`）：

| 配置 | ATE [m] | 平均位置误差 [m] | 前 5 s 均值 [m] | 最大误差 [m] | RPE [m] |
|---|---|---|---|---|---|
| 原设置（初速 1 m/s） | 11.4515 | 10.3736 | 2.1669 | 19.8354 | 0.3767 |
| 仅初速归零 | 7.4900 | 5.8169 | 0.0263 | 14.8462 | 0.3477 |
| 仅补纵向比力 | 8.4263 | 8.2929 | 2.1708 | 10.0698 | 0.1724 |
| 两项都改 | 0.9339 | 0.6726 | 0.0029 | 1.9361 | 0.0166 |
| 两项都改 · 回环前 | 0.1473 | 0.1231 | 0.0029 | 0.3260 | 0.0121 |

（上表第一行的基准可以复现：把当前工作区的代码在 9.7 那条序列上重跑，ATE 与 RPE 是 11.451507 m 与
0.376688 m，与 `log/experiments.csv` 第 34 行、提交版轨迹 `scripts/semi_sim_runs/est_c.tum` 一致。）

读法：初速度与纵向比力各修一半，两个都修才是量级上的修正（11.46 → 0.93 m），而且修好之后自主回环
反而把 0.15 m 抬到 0.93 m，与 8.2 节「误差已经小了，回环就开始拉差」是同一件事。单看平均值，
修初速度（前 5 秒均值 2.17 → 0.03 m）主要是把起步那段拉回来，修纵向比力（RPE 0.3767 → 0.1724）
才是让速度在整个轨迹上跟得上真值；这与评审文档「初速度只能解释起步阶段」的判断方向一致，但它给的
五组数字（11.31 / 12.12 / 2.32 / 1.30 / 0.17 m）与本口径对不上，其中「仅初速归零」在文档里比基准更差
（12.12 对 11.31），本口径是明显更好（7.49 对 11.46）。另有一项重现性核对：不带 `--depth` 的原设置
重新生成与 E8 存档逐位一致（含相机像素），所以上表第一行的基准就是存档本身。

![C 线半仿真对照：五组水平投影，灰线为真值，五栏共用同一坐标范围](figures/c_imu_trajectories.png)

![左：位置误差随时间；右：累计路径长度](figures/c_imu_position_errors.png)

轨迹上看得更直接。原设置与仅初速归零两组的起步误差很快到 1--5 m，约 82 s 之后又跳一档（原设置到
15--20 m），末段压到真值下方 20 m 以外；只补纵向比力那一组形状不再外扩，但整条轨迹转了、平移了，
ATE 仍有 8.43 m；两项都改之后才贴住真值，回环前那一组最紧。五组的估计路程都接近真值（116.7--128.9 m
对 121.9 m，0.96--1.06 倍），所以 C 线的问题不是路程算错，而是速度尺度与真值对不上之后，整条轨迹在
水平面上的朝向和位置漂移。

复现：

```text
py -3 -B scripts/imu_matrix.py
py -3 -B scripts/seq_diff.py data/semi_viral_eee03 data/semi_viral_eee03_imuax a_x
```

`scripts/imu_matrix.py` 跑上表五组；`scripts/seq_diff.py` 核对两份序列只差 IMU 的纵向分量；处理序列的
生成命令与逐位核对结果都写在 `log/vio_imu_matrix.md`。



## 8.7 复现与提交物

```bash
# 平台自检（README 的写法：先进入 platform 目录）
cd platform && py -3 -m unittest test_platform && cd ..
# 注意：从仓库根目录直接跑 `py -3 -m unittest platform.test_platform` 会失败
#（platform/ 没有 __init__.py，模块名被标准库 platform.py 抢占，报
# AttributeError: module 'platform' has no attribute 'test_platform'）。

# 各方向
export OPENBLAS_NUM_THREADS=1
bash track_lidar/experiments/rerun_a_all.sh                     # A 的八条（约 15 min）
py -3 -B -m track_visual.run_experiments                  # B 的三条
py -3 -B -m track_vio.run_experiments --no-log            # C 的主线
py -3 -B scripts/imu_matrix.py                           # 8.6 第五个口径：初速度 / 纵向比力五组对照
py -3 -B scripts/seq_diff.py data/semi_viral_eee03 data/semi_viral_eee03_imuax a_x
                                                          # 核对处理序列只差 IMU 的纵向分量

# 汇总与出图
py -3 -B track_lidar/experiments/collect_table.py         # → log/experiments.csv
py -3 -B -m track_lidar.experiments.make_figures          # → report/figures/a_*.png
py -3 -B scripts/make_figures_c_imu.py                    # → report/figures/c_imu_*.png（8.6 第五个口径）
py -3 -B scripts/make_figures_fusion.py                   # → report/figures/fusion_semi_*.png（8.6 第四个口径）
py -3 -B tools/verify/check_a_metrics.py
py -3 -B tools/verify/check_b_ekf_step.py
py -3 -B tools/verify/check_a_preintegration.py
```

提交物：`track_lidar/`（A 的估计器与实验脚本）、`track_visual/`（B）、`track_vio/`（C）、
`platform/`（三人共用的仿真与评估）、`scripts/make_semi_sim_sequence.py`（半仿真序列生成器，
含 8.6 第五个口径用的 `--imu-longitudinal-accel` 与 `--layout eee03`）、`scripts/imu_matrix.py` 与
`scripts/seq_diff.py`（这两个口径的对照与核对脚本）、`scripts/make_figures_c_imu.py`（第五个口径的
五组轨迹图）、`report/ch5_a_lidar.md` 与本章、
`report/figures/a_*.png`、B/C 的图、`report/figures/c_imu_*.png` 与 `report/figures/fusion_semi_*.png`、
三张 `experiments.csv` 与 `log/experiments.csv`、
`log/fusion_matrix_semi_viral.md`、`log/fusion_matrix_semi_viral_ideal.md` 与 `log/vio_imu_matrix.md`。
