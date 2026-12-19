# KITTI odometry 序列 `00`（备选记录）

> 2026-12-19：本项目公开对照已换成 NTU VIRAL `eee_03`（免登录、整条序列 2.00 GB，见 [../../docs/07_公开数据集选型与计划调整.md](../../docs/07_公开数据集选型与计划调整.md)）。本页只作 KITTI 的备选记录，不再是本项目口径。

本目录**只放本机下载的原始数据**和全组共用的 `gt.tum`。不要把 KITTI 整包推进 Git。  
选型与评估口径见 [../../docs/07_公开数据集选型与计划调整.md](../../docs/07_公开数据集选型与计划调整.md)。

## 下载（官方）

1. 注册并登录：https://www.cvlibs.net/datasets/kitti/  
2. Odometry：https://www.cvlibs.net/datasets/kitti/eval_odometry.php  
   - 必下：`odometry data set (calibration)`、`odometry ground truth poses`  
   - 图像：`odometry data set (grayscale)`（整包约 22 GB；官方无“只下 00”选项，下完后本仓库只保留/只使用 `sequences/00`）  
   - 激光：`odometry data set (velodyne)`（整包约 80 GB；同样只使用 `00`）  
3. IMU（可选，给 C）：Raw 中与 `00` 对应的行程约为 `2011_10_03_drive_0027`  
   https://www.cvlibs.net/datasets/kitti/raw_data.php  

## 建议落盘结构

```text
data/kitti_00/
  README.md                 # 本文件
  gt.tum                    # 由 poses/00.txt 转出，全组共用一份
  sequences/00/
    image_0/  image_1/
    velodyne/
    times.txt
  calib/                    # 或 sequences/00 旁的标定文件，按你们脚本约定
  raw_imu/                  # 可选
  DOWNLOAD_LOG.txt          # 谁下载、日期、保留了哪些子目录（可手写）
```

## 三人怎么用同一份

| 人 | 读什么 | 输出 |
|---|---|---|
| A | Velodyne + `gt.tum` | `track_lidar/est_kitti00.tum` |
| B | `image_0`（+ 标定）+ `gt.tum` | `track_visual/est_kitti00.tum` |
| C | 相机 ± raw IMU + `gt.tum` | `track_vio/est_kitti00.tum` |

`gt.tum` 只生成一次，B/C 只读不改。评估仍用平台的 `evaluate(est, gt.tum)`。  
KITTI 结果单独成表，不要和仿真 ATE 画在同一张对比柱里。

## 生成共用 `gt.tum`（可提前做）

仓库**不能**预置 KITTI 原始包，但可以在有人下载 **odometry ground truth poses**（很小）之后，一键生成并提交 `gt.tum`：

1. 把 `00.txt` 放到下面任一位置：
   - `data/kitti_00/poses/00.txt`（推荐）
   - `data/kitti_00/dataset/poses/00.txt`
2. 若已有序列包，把 `sequences/00/times.txt` 一并放好（没有则脚本用 `0.1 * 帧号`）。
3. 在项目根目录执行：

```text
py -3 scripts/kitti_poses_to_tum.py
py -3 scripts/kitti_poses_to_tum.py --selftest
```

成功后得到 `data/kitti_00/gt.tum`（完整 3D TUM：`t tx ty tz qx qy qz qw`）。  
该文件很小，**可以推进 Git**，三人克隆后直接用，不必每人再转一次。
