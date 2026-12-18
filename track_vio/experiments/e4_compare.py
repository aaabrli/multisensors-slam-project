"""生成E4的纯视觉、纯IMU与已知零偏紧耦合VIO对照。"""
from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

from slam_platform import load_sequence
from track_visual.run_slam import run_slam

from ..inertial_baseline import estimate_inertial
from .experiment_output import plot_errors, save_figure, score_run
from ..tight_coupled import run_tight_vio


def run_e4(data_path, output_directory, *, log=None, report_dir=None):
    data_path = Path(data_path)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    sequence = load_sequence(data_path)

    methods = [
        ("visual_odometry", lambda: run_slam(data_path, use_ba=False, use_loop=False), "BA=0; loop=0"),
        ("visual_ba", lambda: run_slam(data_path, use_loop=False), "BA=1; loop=0"),
        ("visual_ba_loop", lambda: run_slam(data_path), "BA=1; loop=1"),
        ("imu_only", lambda: estimate_inertial(data_path)[0], "initial_speed=1; bias=0"),
        ("vio_local", lambda: run_tight_vio(data_path, use_loop=False)[0], "imu_stride=1; bias=0; loop=0"),
        ("vio_fixed", lambda: run_tight_vio(data_path, loop_mode="fixed")[0], "imu_stride=1; bias=0"),
        ("tight_vio_known_bias", lambda: run_tight_vio(data_path)[0], "imu_stride=1; bias=0"),
    ]
    trajectories, curves = {}, {}
    rows = []
    for name, estimate, config in methods:
        started = perf_counter()
        result = estimate()
        metrics, curves[name] = score_run(
            data_path, output_directory, name, result, perf_counter() - started,
            sequence.meta["seed"], f"python -B -m track_vio.run_experiments; {config}", log=log,
        )
        trajectories[name] = result.poses
        rows.append((name, len(result.times), metrics.ate, metrics.rpe))

    with (output_directory / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["方法", "轨迹点数", "ATE_m", "RPE_m"])
        for name, count, ate, rpe in rows:
            writer.writerow([name, count, f"{ate:.9g}", f"{rpe:.9g}"])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "visual_odometry": "#7570b3",
        "visual_ba_loop": "#e7298a",
        "imu_only": "#d95f02",
        "tight_vio_known_bias": "#1b9e77",
    }
    labels = {
        "visual_odometry": "visual odometry",
        "visual_ba_loop": "visual + BA + loop",
        "imu_only": "IMU only",
        "tight_vio_known_bias": "VIO + redetected loops",
    }
    fig, ax = plt.subplots(figsize=(8.0, 6.2), constrained_layout=True)
    ax.plot(sequence.gt_poses[:, 0], sequence.gt_poses[:, 1], color="#222222", lw=2.3, label="ground truth")
    # 两组无回环 BA 的逐时误差另见配对图。
    for name in labels:
        poses = trajectories[name]
        ax.plot(poses[:, 0], poses[:, 1], color=colors[name], lw=1.25, label=labels[name])
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1))
    save_figure(fig, output_directory, "trajectories.png", report_dir, "c_e4_trajectories.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.6), constrained_layout=True)
    plot_errors(ax, [(curves[k], labels[k], colors[k]) for k in labels])
    save_figure(fig, output_directory, "position_errors.png", report_dir, "c_e4_position_errors.png")
    plt.close(fig)
    return rows
