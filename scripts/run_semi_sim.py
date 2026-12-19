"""在「真实轨迹 + 模型传感器」的半仿真序列上跑 A/B/C 三条线。

三条线各用自己的单序列入口：A 走 `track_lidar.run_slam` 的命令行（它自己写实验表），
B 走 `track_visual.run_slam`，C 走 `track_vio.tight_coupled.run_tight_vio`；后两条在这里
按平台口径（`evaluate_poses`）评分并追加到 `log/experiments.csv`。

这不是公开数据集对照：传感器事件全部由 `platform.slam_platform` 的模型生成，
只有轨迹来自公开数据集（`scripts/make_semi_sim_sequence.py`）。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import append_experiment, evaluate_poses, load_sequence, write_tum  # noqa: E402
from track_visual.run_slam import run_slam as run_visual  # noqa: E402
from track_vio.tight_coupled import run_tight_vio  # noqa: E402

NOTE = "半仿真：真实轨迹 + 平台模型传感器"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="半仿真序列上的三条线对照")
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "semi_viral_eee03")
    parser.add_argument("--csv", type=Path, default=PROJECT / "log" / "experiments.csv")
    parser.add_argument("--prefix", default="E8", help="实验名前缀")
    parser.add_argument("--lines", default="a,b,c", help="跑哪几条线")
    parser.add_argument("--no-log", action="store_true", help="不追加实验表")
    parser.add_argument("--tum-dir", type=Path, default=PROJECT / "scripts" / "semi_sim_runs",
                        help="B、C 估计轨迹写出的目录")
    return parser.parse_args(argv)


def run_a(data, csv_path, name, log):
    command = [
        sys.executable, "-B", "-m", "track_lidar.run_slam",
        "--data", str(data), "--mode", "ekf", "--method", "nn",
        "--sensors", "wheel_odom,lidar_rb", "--seed", "0",
        "--out", str(PROJECT / "track_lidar" / "est_semi_a.tum"), "--name", name,
    ]
    if log:
        command += ["--csv", str(csv_path)]
    print("运行 A：" + " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT, check=True)


def report(label, ate, rpe, map_error, elapsed):
    print(f"{label}：ATE {ate:.6f} m、RPE {rpe:.6f} m、地图误差 {map_error:.6f} m、"
          f"耗时 {elapsed:.1f} s", flush=True)


def main(argv=None):
    args = parse_args(argv)
    data = Path(args.data)
    csv_path = Path(args.csv)
    lines = {item.strip() for item in args.lines.split(",") if item.strip()}
    print(f"序列 {data}（{NOTE}）", flush=True)
    sequence = load_sequence(data)
    dataset = data.name
    Path(args.tum_dir).mkdir(parents=True, exist_ok=True)

    if "a" in lines:
        run_a(data, csv_path, f"{args.prefix}-a-ekf-nn", not args.no_log)

    if "b" in lines:
        started = perf_counter()
        result = run_visual(data)
        elapsed = perf_counter() - started
        ate, rpe, map_error = evaluate_poses(np.asarray(result.times, dtype=float),
                                             np.asarray(result.poses),
                                             sequence.gt_times, sequence.gt_poses)
        report("B 单目+局部 BA+回环", ate, rpe, map_error, elapsed)
        write_tum(Path(args.tum_dir) / "est_b.tum", result.times, result.poses)
        if not args.no_log:
            append_experiment(csv_path, name=f"{args.prefix}-b-visual-ba-loop", seed=0, ate=ate,
                              rpe=rpe, elapsed_s=elapsed, map_error=map_error, dataset=dataset,
                              note=f"{NOTE}；BA=1; loop=1")

    if "c" in lines:
        started = perf_counter()
        result = run_tight_vio(data)[0]
        elapsed = perf_counter() - started
        ate, rpe, map_error = evaluate_poses(np.asarray(result.times, dtype=float),
                                             np.asarray(result.poses),
                                             sequence.gt_times, sequence.gt_poses)
        report("C 相机+IMU 紧耦合 VIO", ate, rpe, map_error, elapsed)
        write_tum(Path(args.tum_dir) / "est_c.tum", result.times, result.poses)
        if not args.no_log:
            append_experiment(csv_path, name=f"{args.prefix}-c-tight-vio", seed=0, ate=ate,
                              rpe=rpe, elapsed_s=elapsed, map_error=map_error, dataset=dataset,
                              note=f"{NOTE}；imu_stride=1; bias=0; loop=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
