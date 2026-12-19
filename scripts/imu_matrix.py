"""C 线在半仿真序列上的初速度与纵向比力对照（报告 8.6 节第五个口径）。

对照两份序列：`data/semi_viral_eee03`（E8 存档，IMU 纵向比力恒为 0）与
`data/semi_viral_eee03_imuax`（同一份序列，只把真值 dv/dt 写进 IMU 的 x 向比力）。
口径：`run_tight_vio(directory, initial_speed=..., loop_mode=...)`，ATE/RPE 用平台的
`evaluate_poses`；平均位置误差是估计位姿与真值按时间插值后的逐帧水平距离。
"""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import evaluate_poses, load_sequence  # noqa: E402
from track_vio.tight_coupled import run_tight_vio  # noqa: E402

ARCHIVE = PROJECT / "data" / "semi_viral_eee03"
ACCEL = PROJECT / "data" / "semi_viral_eee03_imuax"

ROWS = (
    ("原设置", ARCHIVE, 1.0, "redetect"),
    ("仅初速归零", ARCHIVE, 0.0, "redetect"),
    ("仅补纵向比力", ACCEL, 1.0, "redetect"),
    ("两项都改", ACCEL, 0.0, "redetect"),
    ("两项都改 · 回环前", ACCEL, 0.0, "none"),
)


def gt_on(gt_times, gt_poses, times):
    return np.stack([np.interp(times, gt_times, gt_poses[:, k]) for k in range(gt_poses.shape[1])], axis=1)


def main():
    print("%-22s %9s %9s %9s %9s %9s %6s" % ("配置", "ATE[m]", "平均误差", "前5s均值", "最大误差", "RPE[m]", "秒"))
    for label, directory, speed, mode in ROWS:
        sequence = load_sequence(directory)
        started = perf_counter()
        result = run_tight_vio(directory, initial_speed=speed, loop_mode=mode)[0]
        elapsed = perf_counter() - started
        times = np.asarray(result.times, dtype=float)
        poses = np.asarray(result.poses)
        ate, rpe, _ = evaluate_poses(times, poses, sequence.gt_times, sequence.gt_poses)
        on_gt = gt_on(sequence.gt_times, sequence.gt_poses, times)
        norm = np.linalg.norm(poses[:, :2] - on_gt[:, :2], axis=1)
        head = times <= times[0] + 5.0
        print("%-22s %9.4f %9.4f %9.4f %9.4f %9.4f %6.1f" %
              (label, ate, float(norm.mean()), float(norm[head].mean()), float(norm.max()), rpe, elapsed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
