# 共用数据说明

三人只共用这里列出的内容。主实验数字一律来自仿真；公开数据原始包不进 Git。

## 已内置（克隆后即可用）

| 目录 | 种子 | 噪声 | 用途 |
|---|---|---|---|
| `loop_seed0/` | 0 | 有 | **主数据**：E1–E6、三人总表 |
| `loop_seed0_ideal/` | 0 | 无 | 运动学/接口核对；纯轮速积分误差应接近 0 |

每个仿真目录里有：

```text
sequence.npz       事件 + 真值位姿 + 地图 + meta（估计器读这个）
gt.tum             真值轨迹
meta.json          标定与噪声的可读副本
associations.npz   仅评估脚本可读；估计器禁止打开
```

读取：

```python
from slam_platform import load_sequence, evaluate
seq = load_sequence("data/loop_seed0")
events, gt_poses, gt_map = seq
```

## 重新生成（一般不需要）

规格或平台采样逻辑改了之后，在项目根目录执行：

```text
py -3 scripts/regenerate_shared_data.py
```

会覆盖上面两个目录。改完后全组要一起换成新数据，并在例会里记下日期。

## 公开对照：NTU VIRAL `eee_03`（本机下载）

| 文件 | 是否进 Git |
|---|---|
| 序列 zip / 校准 zip | **否**（合计约 2.05 GB） |
| `ntu_viral/README.md` | 是 |
| `ntu_viral/eee_03/gt.tum` | **可以**：一人用公共脚本从官方 CSV 转出后提交，全组共用 |

转真值（需先有官方 `ground_truth/eee_03/ground_truth.csv`）：

```text
py -3 scripts/ntuviral_gt_to_tum.py
```

说明见 [ntu_viral/README.md](ntu_viral/README.md) 与 [../docs/07_公开数据集选型与计划调整.md](../docs/07_公开数据集选型与计划调整.md)。下载链接、SHA-256 与目录约定见 docs/07。KITTI 已不再是本项目口径，它的下载说明留在 [kitti_00/README.md](kitti_00/README.md)，只作备选记录。
