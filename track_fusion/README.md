# 融合线 · 运行说明

四种传感器在平台的仿真序列里同时存在，本线把它们放进同一个 EKF，用开关选择用哪些，
回答「传感器的边际增益」这个问题（出彩点清单里的 P1）。从仓库根目录执行，
使用根目录 `requirements.txt` 的依赖。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -B -m track_fusion.run_fusion --sensors wheel,lidar
.\.venv\Scripts\python.exe -B -m track_fusion.experiments.combinations --seeds 0,1,2
```

`--sensors` 认 `wheel` / `imu` / `lidar` / `camera` 四个短名，逗号分隔，至少要有一个运动源。
初速不传时与 C 线同一规则：开头约 1 s 的像素累计位移低于 4 px 记 0，否则记 1 m/s。
`data/loop_seed0` 取到 1.0，半仿真序列取到 0。`--initial-speed` 可以显式覆盖。
`run_fusion` 输出 `track_fusion/est_fusion.tum`，可选 `--summary` 写 JSON、`--csv` 追加实验表。
`combinations` 跑 10 组组合 × 多个种子、算边际增益，写 `log/fusion_matrix.json` 与
`log/fusion_matrix.md`。

## 状态与观测

状态是 `[px, py, vx, vy, theta]` 加每个路标 2 维。预测两种：轮速增量按恒定角速度的精确弧推进
（与 `slam_platform.conventions` 同一个公式）；IMU 段用 `track_vio.preintegration` 的二维预积分推进。
IMU 开着时轮速不再预测，而是当「纵向速度」观测（陀螺已经定了航向，再让轮速定航向会重复计入）。
更新两种：激光距离方位、相机像素；相机观测模型直接用平台的 `project_pixel`，雅可比用中心差分，
路标两列单独对路标点做差分。路标 id 直接用仿真事件携带的真值 id，数据关联问题留在 A 线的 E2，
所以这里的数字只回答传感器组合，不回答关联。

## 测试

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s track_fusion/tests
```

17 项：观测模型与有限差分对账、协方差正定、弧推进端点、门限、更新收敛、小场景收敛。

## 主结果（平台口径 `evaluate_poses`，不做轨迹对齐；seed 0–2）

seed 0 是三人共用的 `data/loop_seed0`，seed 1、2 由平台的 `generate_sequence` 现生成，
只有噪声实现不同。

| 组合 | ATE s0 [m] | ATE s1 [m] | ATE s2 [m] | ATE 均值 [m] | RPE 均值 [m] | 地图 RMS [m] |
|---|---|---|---|---|---|---|
| wheel | 0.7667 | 1.5037 | 0.9452 | 1.0719 | 0.0159 | — |
| wheel+lidar | 0.0532 | 0.0444 | 0.0373 | 0.0450 | 0.0146 | 0.0408 |
| wheel+camera | 0.1894 | 0.1050 | 0.0842 | 0.1262 | 0.0225 | 0.1200 |
| wheel+lidar+camera | 0.2357 | 0.1686 | 0.0724 | 0.1589 | 0.0146 | 0.1759 |
| imu+lidar | 0.0373 | 0.0352 | 0.0520 | 0.0415 | 0.0138 | 0.0416 |
| imu+camera | 0.2349 | 0.0983 | 0.0720 | 0.1351 | 0.0310 | 0.1090 |
| imu+lidar+camera | 0.1843 | 0.0945 | 0.1066 | 0.1285 | 0.0124 | 0.1398 |
| wheel+imu+lidar | 0.0362 | 0.0381 | 0.0424 | **0.0389** | 0.0121 | 0.0399 |
| wheel+imu+camera | 0.2323 | 0.0723 | 0.0641 | 0.1229 | 0.0220 | 0.1137 |
| wheel+imu+lidar+camera | 0.1781 | 0.0956 | 0.0948 | 0.1228 | **0.0114** | 0.1331 |

三种子均值的边际增益（同一基准下加上一个传感器后 ATE 的减少量，正值表示有帮助）：

| 基准 | 加上 | ATE 减少量 [m] |
|---|---|---|
| wheel | lidar | **+1.0269** |
| wheel | camera | **+0.9457** |
| wheel+lidar | imu | +0.0061 |
| wheel+lidar | camera | **−0.1139** |
| wheel+camera | imu | +0.0033 |
| wheel+camera | lidar | **−0.0327** |
| wheel+lidar+camera | imu | +0.0361 |
| imu+lidar | wheel | +0.0026 |
| imu+lidar | camera | −0.0870 |
| imu+camera | wheel | +0.0122 |
| imu+camera | lidar | +0.0066 |
| imu+lidar+camera | wheel | +0.0057 |
| wheel+imu+lidar | camera | −0.0839 |
| wheel+imu+camera | lidar | +0.0001 |

四条读法：

1. 激光是最有效的一件：只有轮速时加它，ATE 从 1.0719 m 降到 0.0450 m（+1.03 m）。
2. 相机单独加也有帮助（+0.95 m），但结果差一个量级（0.1262 m 对 0.0450 m）。
3. **两个外部观测互相抵消**：wheel+lidar 0.0450 m、wheel+camera 0.1262 m，两个都加反而
   0.1589 m —— 加相机是 −0.1139 m，加激光是 −0.0327 m。相机在任何组合里都把 RPE 压低
   （0.0159 → 0.0114），却把地图 RMS 从 0.036–0.062 m 拉到 0.11–0.18 m。
4. IMU 在激光够用之后几乎没有增益（+0.0061 m），它买的是 RPE（0.0146 → 0.0121）。

参照：A 线自己的 EKF（`track_lidar.run_slam --mode ekf --method nn`）在 `data/loop_seed0` 上是
ATE 0.022446 m、RPE 0.014975 m、地图 0.039 m。本线的 `wheel+lidar` 是另一个实现（没有 A 线的
两次确认与地标管理），只保证同口径可比。

## 半仿真口径（第四个口径）

第 9 章 9.7 的半仿真序列（真实轨迹 + 平台模型传感器）四种事件都在，融合线直接能读。
平台 IMU 已写入纵向比力，初速按开头像素位移自动判断，这条序列上 10 组都是 0。

```powershell
.\.venv\Scripts\python.exe -B -m track_fusion.experiments.combinations --data data/semi_viral_eee03 `
    --label P1semi --out log/fusion_matrix_semi_viral.json --markdown log/fusion_matrix_semi_viral.md `
    --dump-dir track_fusion/runs/semi_viral_eee03
.\.venv\Scripts\python.exe -B -m track_fusion.experiments.combinations --data data/semi_viral_eee03_ideal `
    --label P1semi-ideal --out log/fusion_matrix_semi_viral_ideal.json `
    --markdown log/fusion_matrix_semi_viral_ideal.md --dump-dir track_fusion/runs/semi_viral_eee03_ideal
```

| 组合 | 带噪声 ATE [m] | RPE [m] | 地图 RMS [m] | 最大误差 [m] | 无噪声 ATE [m] |
|---|---|---|---|---|---|
| wheel | 0.1776 | 0.0158 | — | 0.4338 | 0.0031 |
| wheel+lidar | 0.0260 | 0.0149 | 0.0170 | 0.0550 | 0.0004 |
| wheel+camera | 0.0367 | 0.0174 | 0.0352 | 0.0792 | 0.0012 |
| wheel+lidar+camera | 0.0487 | 0.0137 | 0.0525 | 0.1051 | 0.0004 |
| imu+lidar | **0.0240** | 0.0127 | 0.0205 | 0.1216 | 0.0012 |
| imu+camera | 0.0460 | 0.0212 | 0.0502 | 0.3137 | 0.0029 |
| imu+lidar+camera | 0.0367 | 0.0115 | 0.0470 | 0.1356 | 0.0010 |
| wheel+imu+lidar | 0.0289 | 0.0121 | 0.0245 | 0.0966 | 0.0025 |
| wheel+imu+camera | 0.0455 | 0.0160 | 0.0430 | 0.1371 | 0.0070 |
| wheel+imu+lidar+camera | 0.0398 | **0.0101** | 0.0452 | 0.1188 | 0.0021 |

10 组的更新全部接受。最好的 ATE 是 `imu+lidar` 0.0240 m，最好的 RPE 是四传感器全开的 0.0101 m。
激光已经在用时再加相机，ATE 和地图都会变差，与平台序列上的机制相同。无噪声时 10 组都在 7 mm 以内。
图在 `report/figures/fusion_semi_*.png`，完整读法见第 8.6 节。

修正前，旧序列的 IMU 纵向比力恒为 0，六个以 IMU 作运动源的组合崩到 22.6–67.8 m。
轮速系四组当时已经是 0.0260–0.0487 m，与上表相同。

## 已知限制

- 相机像素的深度来自地面平面模型（`landmark_z`），掠射角上会放大像素噪声，所以相机把地图
  拉偏到 0.11–0.18 m，而激光只有 0.036–0.062 m。第 3 条读法就是这个机制的直接后果。
- 全部结果来自平台仿真：机体恒在 z = 0、路标落在一张水平面上。真实数据
  （`data/ntu_viral/eee_03`）是三维运动，平面几何不适用，详见
  [第 9 章](../report/ch9_ntuviral.md) 第 9.7 节。
- 实验表行以 `P1-<组合>-s<种子>` 记入 [log/experiments.csv](../log/experiments.csv)。
