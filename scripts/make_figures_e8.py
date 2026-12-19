"""E8 半仿真对照的图：三条线的水平轨迹与位置误差随时间。

用法（仓库根目录）：
  py -3 -B scripts/make_figures_e8.py

读 A/B/C 的 TUM 与 `data/semi_viral_eee03/gt.tum`，写出
`report/figures/e8_trajectories.png`，并打印各线的世界系位置 RMS（不做对齐），
与平台 `evaluate_poses` 同口径。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]

LINES = (
    ("A 轮速+激光 EKF-SLAM", "track_lidar/est_semi_a.tum", "#1f77b4"),
    ("B 单目+局部 BA+回环", "scripts/semi_sim_runs/est_b.tum", "#2ca02c"),
    ("C 相机+IMU 紧耦合", "scripts/semi_sim_runs/est_c.tum", "#ff7f0e"),
)


def read_tum(path):
    table = np.loadtxt(path)
    return table[:, 0], table[:, 1:4]


def scores(times, poses, gt_times, gt):
    """世界系位置 RMS（不对齐），与平台 evaluate_poses 的 ATE 同口径。"""
    x = np.interp(times, gt_times, gt[:, 0])
    y = np.interp(times, gt_times, gt[:, 1])
    error = np.linalg.norm(np.column_stack([x, y]) - poses[:, :2], axis=1)
    return float(np.sqrt((error ** 2).mean())), error


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="E8 半仿真对照的图")
    parser.add_argument("--data", default=str(PROJECT / "data" / "semi_viral_eee03"))
    parser.add_argument("--figures", default=str(PROJECT / "report" / "figures"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    gt_times, gt = read_tum(Path(args.data) / "gt.tum")
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    lines = []

    axis = axes[0]
    axis.plot(gt[:, 0], gt[:, 1], "k-", lw=1.6, label="真值（Leica 位置）")
    axis.plot(gt[0, 0], gt[0, 1], "ko", ms=5)
    axis.set_aspect("equal")
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_title("水平投影（未对齐）")
    axis.grid(alpha=0.3)

    axis = axes[1]
    for label, relative, colour in LINES:
        path = PROJECT / relative
        if not path.exists():
            print(f"缺 {path}，跳过 {label}")
            continue
        times, poses = read_tum(path)
        ate, error = scores(times, poses, gt_times, gt)
        lines.append((label, colour, times, error, ate, poses))
        axis.plot(times - times[0], error, color=colour, lw=1.0, label=f"{label}：{ate:.3f} m")
    axis.plot(gt_times - gt_times[0], np.zeros_like(gt_times), "k--", lw=1.0, label="真值（0）")
    axis.set_yscale("symlog", linthresh=0.05)
    axis.set_xlabel("t [s]")
    axis.set_ylabel("位置误差 [m]")
    axis.set_title("位置误差（世界系，未对齐）")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, loc="best")

    for label, colour, times, error, ate, poses in lines:
        axes[0].plot(poses[:, 0], poses[:, 1], color=colour, lw=1.1,
                     label=f"{label}：{ate:.3f} m")
    axes[0].legend(fontsize=8, loc="best")

    figure.suptitle("E8 半仿真对照：真实轨迹 + 模型传感器（150.8 s、路径 121.87 m）")
    figure.tight_layout()
    figure.savefig(Path(args.figures) / "e8_trajectories.png", dpi=144)
    plt.close(figure)

    for label, colour, times, error, ate, poses in lines:
        print(f"{label}：世界系位置 RMS {ate:.6f} m、最大 {error.max():.3f} m、"
              f"估计总路程 {np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum():.2f} m")
    print(f"真值总路程 {np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1).sum():.2f} m")
    print(f"写出 {Path(args.figures) / 'e8_trajectories.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
