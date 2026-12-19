# SLAM 大作业 · 总体方案与三人分工

> 题面要点：实现经典 SLAM；可扩展到 VIO；**以传感器重点体现不同研究方向**。  
> 平台用法见 [接口文档.md](接口文档.md)；每人任务见 [03_SLAM大作业_任务书.md](03_SLAM大作业_任务书.md)；数据集见 [07_公开数据集选型与计划调整.md](07_公开数据集选型与计划调整.md)。

---

## 0. 一句话

**一套共享仿真/评估 + 三条传感器线**，不是三个人各做一套互不相干的工程。

- 共享层：`platform/slam_platform/`（同一份 `loop_seed0`、同一套 TUM / ATE/RPE）
- 估计器：各自写在 `track_lidar/` / `track_visual/` / `track_vio/`，不要改平台接口
- 语言：Python 3.11 + numpy 手写核心（不用 g2o / GTSAM / Ceres 做主求解）

---

## 1. 架构

```
真值/数据 ──▶ platform/slam_platform/（仿真 · TUM · evaluate · NEES）
                    ▲           ▲           ▲
            track_lidar/  track_visual/  track_vio/
            激光 EKF-SLAM   视觉 SLAM      视觉惯性 VIO
```

| 方案 | 结论 |
|---|---|
| 三人各写仿真 | 否：坐标与评估对不齐 |
| 共享平台 + 三条估计器 | **采用（已落地）** |
| 三人合做一套 VIO | 否：体现不出「传感器重点」 |

---

## 2. 三人分工

| 角色 | 目录 | 传感器 | 主算法 | 扩展（每人只做一个） | 定位 |
|---|---|---|---|---|---|
| **A** | `track_lidar/` | 轮速 + 2D 激光 range-bearing | EKF-SLAM、数据关联、NEES | JCBB + 回环 | 经典状态空间基准 |
| **B** | `track_visual/` | 单目相机 | 对极/三角化、关键帧、局部 BA | 局部 BA + 位姿图回环 | 几何与优化 |
| **C** | `track_vio/` | IMU + 单目相机 | 预积分、零偏、紧耦合 VIO | 预积分 + 紧耦合（含零偏） | 时序与耦合 |

**共同**：读同一份仿真；用同一个 `evaluate`；报告各写一章 + 一人统稿；答辩各讲自己的线。

**可互相复用、但不塞进 platform**：B 的 `lsq` 可供 C 用；C 的预积分结果可作 A 的对照。

---

## 3. 统一约定（跟平台走）

细节以 [接口文档.md](接口文档.md) 为准，这里只列硬规则：

| 项 | 约定 |
|---|---|
| 2D 位姿 | `[px, py, theta]`，米 / 弧度 |
| 角度 | `wrap_angle` → `(-π, π]`，**`±π` 一律写成 `+π`** |
| 轨迹 | TUM 八列；平面 `tz=0`，`qw ≥ 0` |
| 评估 | `slam_platform.evaluate`，仿真世界系，**不对齐轨迹** |
| 实验记录 | 各线 `track_*/experiments.csv`（`append_experiment`） |
| 主数据 | 全组共用 `data/loop_seed0`，不要各自再生成一份来比误差 |

估计器侧协议草案（滤波/BA/关联）见 [02_SLAM大作业_接口与验收契约.md](02_SLAM大作业_接口与验收契约.md)。

---

## 4. 交付物与目录

```
SLAM_Project/
├── README.md
├── app_gui.py
├── docs/                 # 本文件等
├── platform/             # 共享仿真与评估（勿改语义）
├── data/loop_seed0/      # 主仿真（已内置）
├── data/ntu_viral/       # 公开对照说明（免登录镜像，本机下载）
├── track_lidar/          # A：est.tum、experiments.csv、脚本
├── track_visual/         # B
├── track_vio/            # C
├── report/               # 各章 + 图
└── 提交材料/              # 最终打包
```

每人至少交：可跑代码、一条 TUM、本线 csv 里至少一行、报告章节（有图有数字）。

---

## 5. 报告骨架（分工对应章节）

1. 摘要与三人贡献  
2. 引言（多源融合 → SLAM）  
3. 问题形式化（对齐教程 Part I 记法）  
4. 架构：共享平台 + 三线  
5. A 线：EKF-SLAM  
6. B 线：视觉 SLAM  
7. C 线：VIO  
8. 统一评估与横向对比（总表）  
9. 讨论与结论  
10. AI 使用声明 / 参考文献 / 附录  

AI 声明按实际工具与模型填写；数字须能从 csv / 脚本重跑。

---

## 6. 参考材料

| 材料 | 用途 |
|---|---|
| `SLAMTutorial1/2.pdf` | 报告公式与综述骨架 |
| `.wiki/concepts/` | 知识点蒸馏 |
| `Project_2` 的 EKF / verify | A 线可迁入 `track_lidar/` |
| NTU VIRAL `eee_03` | 公开对照（免登录、2.00 GB）；E7 实做结果：A 出数字，B/C 的平面假设不适用，见 `report/ch9_ntuviral.md` 与 `07` |
