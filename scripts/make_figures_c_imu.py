"""C 线在半仿真序列上的初速度 / 纵向比力对照图。

用法（仓库根目录）：
  py -3 -B scripts/make_figures_c_imu.py

跑 `track_vio.tight_coupled.run_tight_vio` 的五组配置（原设置、仅初速归零、仅补纵向比力、
两项都改、两项都改·回环前），写出 `report/figures/c_imu_trajectories.png`（五栏水平投影，
共用同一坐标范围）与 `report/figures/c_imu_position_errors.png`（左：位置误差随时间；
右：累计路径长度）。数字口径与平台 `evaluate_poses` 一致：世界系位置 RMS，不做轨迹对齐；
真值经 `load_sequence` 读入（两个数据集的真值逐位相同），RPE 需要真值位姿里的航向列。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import evaluate_poses, load_sequence  # noqa: E402
from track_vio.tight_coupled import run_tight_vio  # noqa: E402

ARCHIVE = PROJECT / "data" / "semi_viral_eee03"
ACCEL = PROJECT / "data" / "semi_viral_eee03_imuax"

ROWS = (
    ("原设置（初速 1 m/s）", ARCHIVE, 1.0, "redetect", "#d62728"),
    ("仅初速归零", ARCHIVE, 0.0, "redetect", "#ff7f0e"),
    ("仅补纵向比力", ACCEL, 1.0, "redetect", "#9467bd"),
    ("两项都改", ACCEL, 0.0, "redetect", "#1f77b4"),
    ("两项都改 · 回环前", ACCEL, 0.0, "none", "#2ca02c"),
)


def load_gt(data):
    """真值取 load_sequence，与平台 evaluate_poses、报告表格同一口径。

    注意不能只读 `gt.tum` 的前三列：RPE 比较的是机体位移，需要真值位姿里的航向列，
    少了航向列算出来的 RPE 会对不上报告里的数字。
    """
    sequence = load_sequence(data)
    return np.asarray(sequence.gt_times, dtype=float), np.asarray(sequence.gt_poses, dtype=float)


def gt_on(gt_times, gt, times):
    return np.column_stack([np.interp(times, gt_times, gt[:, k]) for k in range(gt.shape[1])])


def path_length(xy):
    return float(np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1).sum())


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="C 线初速度 / 纵向比力对照图")
    parser.add_argument("--data", default=str(ARCHIVE))
    parser.add_argument("--figures", default=str(PROJECT / "report" / "figures"))
    return parser.parse_args(argv)


def collect(args, gt_times, gt):
    rows = []
    for label, directory, speed, mode, colour in ROWS:
        started = perf_counter()
        result = run_tight_vio(directory, initial_speed=speed, loop_mode=mode)[0]
        elapsed = perf_counter() - started
        times = np.asarray(result.times, dtype=float)
        poses = np.asarray(result.poses)
        ate, rpe, _ = evaluate_poses(times, poses, gt_times, gt)
        error = np.linalg.norm(poses[:, :2] - gt_on(gt_times, gt, times)[:, :2], axis=1)
        head = times <= times[0] + 5.0
        rows.append({"label": label, "colour": colour, "times": times, "poses": poses,
                     "ate": ate, "rpe": rpe, "error": error, "elapsed": elapsed,
                     "mean": float(error.mean()), "head": float(error[head].mean()),
                     "length": path_length(poses)})
    return rows


def fig_trajectories(gt, rows, out_path):
    """五栏各画一条估计的水平投影，共用同一坐标范围，方便直接比较谁贴住真值。"""
    figure, axes = plt.subplots(1, len(rows), figsize=(15.0, 3.9))
    extent = [gt[:, :2]] + [row["poses"][:, :2] for row in rows]
    low = np.min([values.min(axis=0) for values in extent], axis=0)
    high = np.max([values.max(axis=0) for values in extent], axis=0)
    pad = 0.08 * max(float(high[0] - low[0]), float(high[1] - low[1]))
    for axis, row in zip(axes, rows):
        axis.plot(gt[:, 0], gt[:, 1], color="0.6", lw=2.6, label="真值", zorder=2)
        axis.plot(row["poses"][:, 0], row["poses"][:, 1], color=row["colour"], lw=1.1,
                  label=row["label"], zorder=3)
        axis.plot(gt[0, 0], gt[0, 1], "ko", ms=4)
        axis.set_xlim(low[0] - pad, high[0] + pad)
        axis.set_ylim(low[1] - pad, high[1] + pad)
        axis.set_aspect("equal")
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=9)
        axis.set_xlabel("x [m]", fontsize=10)
        axis.set_title(f"{row['label']}　ATE {row['ate']:.3f} m", fontsize=11)
        axis.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("y [m]", fontsize=10)
    figure.suptitle("C 线半仿真对照：初速度与纵向比力的五组水平投影（未对齐，同一坐标范围）",
                    fontsize=13)
    figure.tight_layout()
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def fig_errors(gt_times, gt, rows, out_path):
    """左：位置误差随时间；右：累计路径长度。"""
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
    axis = axes[0]
    axis.plot(gt_times - gt_times[0], np.zeros_like(gt_times), "k--", lw=1.0, label="真值（0）")
    for row in rows:
        axis.plot(row["times"] - row["times"][0], row["error"], color=row["colour"], lw=1.0,
                  label=f"{row['label']}：{row['ate']:.3f} m")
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
    for row in rows:
        axis.plot(row["times"] - row["times"][0],
                  np.concatenate([[0.0], np.cumsum(
                      np.linalg.norm(np.diff(row["poses"][:, :2], axis=0), axis=1))]),
                  color=row["colour"], lw=1.1,
                  label=f"{row['label']} {row['length']:.1f} m（{row['length'] / truth:.2f}×）")
    axis.set_xlabel("t [s]")
    axis.set_ylabel("累计路径长度 [m]")
    axis.set_title("累计路径长度")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8, loc="best")

    figure.suptitle("C 线半仿真对照：位置误差与累计路径（150.8 s、真值路径 121.87 m）", fontsize=13)
    figure.tight_layout()
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    gt_times, gt = load_gt(args.data)
    rows = collect(args, gt_times, gt)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    fig_trajectories(gt, rows, figures / "c_imu_trajectories.png")
    fig_errors(gt_times, gt, rows, figures / "c_imu_position_errors.png")
    truth = path_length(gt)
    print(f"真值：路径 {truth:.2f} m、{len(gt_times)} 个位姿")
    for row in rows:
        print("%-24s ATE %8.4f m、平均 %8.4f、前5s %8.4f、最大 %8.4f、RPE %7.4f、"
              "估计路程 %7.2f m（%.3f×）、%.1f s"
              % (row["label"], row["ate"], row["mean"], row["head"], row["error"].max(),
                 row["rpe"], row["length"], row["length"] / truth, row["elapsed"]))
    print(f"写出 {figures / 'c_imu_trajectories.png'}、{figures / 'c_imu_position_errors.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
