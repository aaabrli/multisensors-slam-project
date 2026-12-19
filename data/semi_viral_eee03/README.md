# 半仿真序列：真实轨迹 + 模型传感器

**这不是公开数据集对照。** 轨迹的形状与时间来自公开数据集 NTU VIRAL `eee_03` 的 Leica 棱镜真值；
传感器事件全部由 `platform/slam_platform` 的模型生成，速率、噪声与 `data/loop_seed0` 相同。

- 上游：`data/ntu_viral/eee_03/gt.tum`，SHA-256 记在 `meta.json` 的 `source.trajectory_sha256`。
- 生成：`py -3 -B scripts/make_semi_sim_sequence.py`；加 `--ideal` 生成无噪声版。
- 测评：`py -3 -B scripts/run_semi_sim.py`。
- 本目录是带平台噪声的版本；`data/semi_viral_eee03_ideal/` 是无噪声版本。

序列本身：15076 个 100 Hz 真值采样点、150.8 s、路径长 121.87 m；路标 15 个，到轨迹距离中位
6.08 m；同一口径下激光可见路标中位 13、相机中位 3（参照 `data/loop_seed0` 是 19 和 2.8）。

三条线的结果（`log/experiments.csv` 的 `E8-*` 行）：

| 线 | ATE [m] | RPE [m] |
|---|---|---|
| A 轮速 + 激光 EKF-SLAM | 0.021095 | 0.014917 |
| B 单目 + 局部 BA + 回环 | 12.976 | 0.216161 |
| C 相机 + IMU 紧耦合 VIO | 11.452 | 0.376688 |

解释与限制写在 [第九章 9.7 节](../report/ch9_ntuviral.md)：这条序列上 A 线可用，B、C 相对平台
自己的设计序列（无噪声 ATE 0.526 m / 0.00906 m）明显退化，原因在轨迹的转向量（2618° / 121.9 m
对 720° / 185.6 m），不在传感器噪声。序列的航向由位置差分推得（原真值没有姿态），精度受原真值
的厘米级噪声限制；静止段（占 6.7%）的航向是插值出来的，不是观测量。
