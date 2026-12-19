# 公开数据：NTU VIRAL `eee_03`

E7 公开数据对照用的真实序列。**图像、点云、IMU 不进 Git**（见仓库根 `.gitignore`），
按下面「重新生成」的命令在本机跑一遍即可；本目录只跟踪说明、标定、真值与元数据。

## 来源与核验

| 项 | 值 |
|---|---|
| 数据集 | NTU VIRAL（NTU-ARIS），18 条序列 / 6 个环境 |
| 本序列 | `eee_03` — EEE central carpark，181.35 s，2.00 GB |
| 下载镜像 | <https://huggingface.co/datasets/Yuan-Shenghai/NTU-VIRAL-DATASET> |
| 官方页面 | <https://ntu-aris.github.io/ntu_viral_dataset/> |
| 许可 | 数据 CC BY-NC-SA 4.0（论文 *NTU VIRAL: A visual-inertial-ranging-lidar dataset, from an aerial vehicle viewpoint*, IJRR 2022） |
| 下载日期 | 2026-12-19 |

下载的三个文件与仓库里的 `SHA256SUMS.txt` 逐字符一致（`sha256sum` 实测 2026-12-19）：

| 文件 | 字节 | 官方 SHA-256（前 8 位） |
|---|---|---|
| `sequences/eee_03.zip` | 1 995 367 404 | `c842b269` |
| `calibration/calib_stereo.zip` | 51 118 082 | `8ac15814` |
| `ground_truth/eee_03/ground_truth.csv` | 352 902 | `3bac0b43` |

## 目录内容

| 路径 | 大小 | 说明 |
|---|---|---|
| `eee_03/gt.tum` | 0.4 MB | 真值轨迹，TUM 八列（棱镜位置，无姿态），2990 行 |
| `eee_03/ground_truth.csv` | 0.35 MB | 官方真值原始 CSV（纳秒时间戳） |
| `eee_03/SHA256SUMS.txt` | 7 KB | 官方校验清单 |
| `eee_03/calib/*.yaml` | 5 KB | 官方标定：两目相机、VectorNav、棱镜杆臂、两台激光 |
| `eee_03/meta.json` | 5 KB | 话题、频率、内参、外参、杆臂、时间范围的可读副本 |
| `eee_03/image_0/` | 1813 帧 | 左目（`/left/image_raw`，mono8 752×480，原始畸变） |
| `eee_03/image_1/` | 1813 帧 | 右目（`/right/image_raw`） |
| `eee_03/lidar_horz.bin` | 476 MB | 水平 Ouster OS1-16 点云，每帧 float32 `(16384,4)` = x y z intensity |
| `eee_03/lidar_horz_index.csv` | 70 KB | 每帧的 `idx,t,start_point,num_points`（对齐 `.bin` 的偏移） |
| `eee_03/imu.csv` | 9 MB | `/imu/imu` 70475 行：`t wx wy wz ax ay az qx qy qz qw` |

序列共 1814 帧激光、1813×2 帧图像、70475 条 IMU、2990 条真值。
`camera_left.yaml` 没有像素时间偏移之外的额外同步信息：官方说明两目最多差 3 ms。

## 坐标与单位（写代码前必读）

官方 Fig.1 把机体坐标轴画成 **x 前、y 右、z 下（FRD）**，不是常见的 x 前 y 左 z 上。
README 里「棱镜离 IMU 原点约 0.4 m」与 `t_body_prism.z = -0.273` 一起读，正好说明棱镜在
机体**上方** 0.27 m（机顶桅杆），水平激光 `z = +0.055` 表示它在原点**下方** 5.5 cm。

| 量 | 约定 |
|---|---|
| 机体 / IMU | FRD：x 前、y 右、z 下；`T_Body_Imu = I` |
| 水平激光 | `T_Body_Lidar` 旋转 = I，平移 `(-0.050, 0, +0.055)`；点云是激光系下的 xyz（米） |
| 相机 | 原始畸变图；内参 `fx fy cx cy k1 k2 p1 p2` 在 `meta.json`；`T_Body_Cam` 是 Kalibr 结果 |
| IMU | `linear_acceleration` 是机体 FRD 下的比力（单位 m/s²）：静止实测 `(0,0,-9.6)`，`|a|` 中位 9.64（不是 g）；陀螺单位 rad/s |
| IMU 姿态 | `orientation` 是机体系到 **NED** 的四元数（VectorNav 融合结果，含 yaw）；数据本身没有姿态真值 |
| 真值 | Leica 棱镜位置，本地坐标 **z 朝上**（高度 0–4.75 m），采样中位 50 ms，无姿态 |

常用换算：

```python
# FRD → FLU（z 朝上，很多库默认）
p_flu = np.stack([p_frd[..., 0], -p_frd[..., 1], -p_frd[..., 2]], axis=-1)
# NED 向量 → ENU（z 朝上）：换 x/y 并翻 z
v_enu = np.stack([v_ned[..., 1], v_ned[..., 0], -v_ned[..., 2]], axis=-1)
# 直接把机体位姿转成真值口径（官方公式，R 用估计器自己的姿态）
p_world_prism = p_world_body + R_world_body @ np.array([-0.293656, -0.012288, -0.273095])
```

## 评估口径（官方 EVALUATION.md）

1. 用方法声明的传感器估位姿；
2. 用官方外参把机体轨迹转到棱镜位置（上式），**不要在世界系里减一个固定偏移**；
3. 与 Leica 位置按 **0.1 s** 阈值做时间关联；
4. **允许刚体对齐，但必须在报告里写明**；只比位置（没有姿态真值）。

真值与 bag 的时间重叠是 `1609060363.469 – 1609060514.224 s`（**150.8 s**）：序列开头约 29 s
没有真值，任何评估都要先按这个区间裁剪。

## 重新生成

```bash
# 1) 下载（可断点续传，约 2.05 GB；国内建议挂夜里）
BASE=https://huggingface.co/datasets/Yuan-Shenghai/NTU-VIRAL-DATASET/resolve/main
curl -C - -L -o eee_03.zip        "$BASE/sequences/eee_03.zip"
curl -C - -L -o calib_stereo.zip  "$BASE/calibration/calib_stereo.zip"
curl -C - -L -o ground_truth.csv  "$BASE/ground_truth/eee_03/ground_truth.csv"
sha256sum -c <(grep -E "eee_03.zip|calib_stereo.zip|ground_truth.csv" SHA256SUMS.txt)

# 2) 解包（zip 内的 8 个文件：bag + 7 个 yaml）
py -3 -m zipfile -e eee_03.zip extracted/eee_03

# 3) 转成本目录（需要 rosbags：py -3 -m pip install rosbags）
py -3 scripts/ntuviral_gt_to_tum.py --csv ground_truth.csv --out eee_03/gt.tum
py -3 scripts/ntuviral_bag_to_dataset.py --bag extracted/eee_03/eee_03/eee_03.bag \
    --out eee_03 --cameras both --lidar horz --imu vector
```

两个脚本都自带 `--selftest`（`ntuviral_gt_to_tum.py --selftest` 检查字段解析、纳秒换算与八列输出），
`ntuviral_bag_to_dataset.py` 的 `--start/--duration` 可以只转一小段用于调试。

## 已知限制（报告里要写）

- 真值只覆盖最后 150.8 s，前 29 s 只能看传感器自身；
- 真值只有位置、没有姿态，四元数恒为单位；
- 图像与激光、IMU 都不是硬件同步（相机最多差 3 ms，Ouster 时间戳有抖动，官方另给 restamp 工具）；
- 点云没有做运动去斜（deskew），10 Hz 下的运动畸变约 1 cm 量级（本序列平均速度只有 0.85 m/s）；
- 无人机航迹只有 127.8 m、高度 0–4.75 m，是慢速低空飞行（EEE 中央停车场），
  与仿真里 2D 激光 + 轮速的封闭园区是两个不同的场景，两者数字不能横比。
