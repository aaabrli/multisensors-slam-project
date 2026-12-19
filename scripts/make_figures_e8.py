"""E8 半仿真对照的图：三条线各一张水平投影，另加位置误差与累计路径。

用法（仓库根目录）：
  py -3 -B scripts/make_figures_e8.py

读 A/B/C 的 TUM 与 `data/semi_viral_eee03/gt.tum`，写出
`report/figures/e8_trajectories.png`（三栏，每栏一条线加真值，共用同一坐标范围）与
`report/figures/e8_position_errors.png`（左：位置误差随时间；右：累计路径长度）。
数字口径与平台 `evaluate_poses` 一致：世界系位置 RMS，不做轨迹对齐。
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


def path_length(xy):
    return float(np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1).sum())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="E8 半仿真对照的图")
    parser.add_argument("--data", default=str(PROJECT / "data" / "semi_viral_eee03"))
    parser.add_argument("--figures", default=str(PROJECT / "report" / "figures"))
    return parser.parse_args(argv)


def collect(gt_times, gt):
    lines = []
    for label, relative, colour in LINES:
        path = PROJECT / relative
        if not path.exists():
            print(f"缺 {path}，跳过 {label}")
            continue
        times, poses = read_tum(path)
        ate, error = scores(times, poses, gt_times, gt)
        lines.append({"label": label, "colour": colour, "times": times, "poses": poses,
                      "ate": ate, "error": error})
    return lines


def fig_trajectories(gt, lines, out_path):
    """三栏各画一条线的水平投影，共用同一坐标范围，方便直接比较谁贴住真值。"""
    figure, axes = plt.subplots(1, 3, figsize=(9.6, 4.2))
    extent = [gt[:, :2]] + [line["poses"][:, :2] for line in lines]
    low = np.min([values.min(axis=0) for values in extent], axis=0)
    high = np.max([values.max(axis=0) for values in extent], axis=0)
    pad = 0.08 * max(float(high[0] - low[0]), float(high[1] - low[1]))
    for axis, line in zip(axes, lines):
        axis.plot(gt[:, 0], gt[:, 1], color="0.6", lw=2.8, label="真值", zorder=2)
        axis.plot(line["poses"][:, 0], line["poses"][:, 1], color=line["colour"], lw=1.1,
                  label=line["label"], zorder=3)
        axis.plot(gt[0, 0], gt[0, 1], "ko", ms=4)
        axis.set_xlim(low[0] - pad, high[0] + pad)
        axis.set_ylim(low[1] - pad, high[1] + pad)
        axis.set_aspect("equal")
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=10)
        axis.set_xlabel("x [m]", fontsize=11)
        axis.set_title(f"{line['label']}　ATE {line['ate']:.3f} m", fontsize=12)
        axis.legend(fontsize=9, loc="upper left")
    axes[0].set_ylabel("y [m]", fontsize=11)
    figure.suptitle("E8 半仿真对照：三条线的水平投影（未对齐，同一坐标范围）", fontsize=13)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def fig_errors(gt_times, gt, lines, out_path):
    """左：位置误差随时间；右：累计路径长度（能看到 B/C 的里程是不是也在跑）。"""
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    axis = axes[0]
    axis.plot(gt_times - gt_times[0], np.zeros_like(gt_times), "k--", lw=1.0, label="真值（0）")
    for line in lines:
        axis.plot(line["times"] - line["times"][0], line["error"], color=line["colour"], lw=1.0,
                  label=f"{line['label']}：{line['ate']:.3f} m")
    axis.set_yscale("symlog", linthresh=0.05)
    axis.set_xlabel("t [s]")
    axis.set_ylabel("位置误差 [m]")
    axis.set_title("位置误差（世界系，未对齐）")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, loc="best")

    axis = axes[1]
    truth = path_length(gt)
    axis.plot(gt_times - gt_times[0],
              np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]),
              "k--", lw=1.4, label=f"真值 {truth:.1f} m")
    for line in lines:
        length = path_length(line["poses"])
        axis.plot(line["times"] - line["times"][0],
                  np.concatenate([[0.0], np.cumsum(
                      np.linalg.norm(np.diff(line["poses"][:, :2], axis=0), axis=1))]),
                  color=line["colour"], lw=1.1,
                  label=f"{line['label']} {length:.1f} m（{length / truth:.2f}×）")
    axis.set_xlabel("t [s]")
    axis.set_ylabel("累计路径长度 [m]")
    axis.set_title("累计路径长度")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, loc="best")

    figure.suptitle("E8 半仿真对照：位置误差与累计路径（150.8 s、真值路径 121.87 m）")
    figure.tight_layout()
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    gt_times, gt = read_tum(Path(args.data) / "gt.tum")
    lines = collect(gt_times, gt)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    fig_trajectories(gt, lines, figures / "e8_trajectories.png")
    fig_errors(gt_times, gt, lines, figures / "e8_position_errors.png")
    truth = path_length(gt)
    print(f"真值：路径 {truth:.2f} m、{len(gt_times)} 个位姿")
    for line in lines:
        length = path_length(line["poses"])
        print(f"{line['label']}：世界系位置 RMS {line['ate']:.6f} m、最大 "
              f"{line['error'].max():.3f} m、估计总路程 {length:.2f} m（{length / truth:.3f}×）")
    print(f"写出 {figures / 'e8_trajectories.png'}、{figures / 'e8_position_errors.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
