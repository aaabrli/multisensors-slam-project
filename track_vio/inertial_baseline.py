"""用二维 IMU 预积分生成纯惯性基线轨迹。"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
PLATFORM = PROJECT / "platform"
sys.path.insert(0, str(PLATFORM))

from slam_platform import append_experiment, evaluate, load_sequence, wrap_angle, write_tum

if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT))
    from track_vio.event_buffer import build_frame_intervals
    from track_vio.preintegration import ImuNoise, preintegrate, rotation2
else:
    from .event_buffer import build_frame_intervals
    from .preintegration import ImuNoise, preintegrate, rotation2


@dataclass(frozen=True)
class BaselineResult:
    times: np.ndarray
    poses: np.ndarray
    velocities: np.ndarray
    covariance_traces: np.ndarray


def estimate_inertial(
    data_path,
    *,
    initial_speed: float = 1.0,
    gyro_bias: float = 0.0,
    accel_bias=(0.0, 0.0),
) -> tuple[BaselineResult, object]:
    """估计纯惯性轨迹；真值只用于平台规定的已知初始位姿。"""
    seq = load_sequence(data_path)
    if not np.isfinite(initial_speed):
        raise ValueError("initial_speed 必须是有限数")
    t0 = float(seq.meta.get("t0", 0.0))
    intervals = build_frame_intervals(seq.events, initial_time=t0)
    if not intervals:
        raise ValueError("没有可预积分的相机帧区间")

    pose = seq.gt_poses[0].copy()
    velocity = initial_speed * np.array([np.cos(pose[2]), np.sin(pose[2])], dtype=float)
    times = [t0]
    poses = [pose.copy()]
    velocities = [velocity.copy()]
    covariance_traces = [0.0]
    imu_meta = seq.meta["imu"]
    noise = ImuNoise(
        sigma_gyro=float(imu_meta["sigma_gyro"]),
        sigma_accel=float(imu_meta["sigma_acc"]),
    )

    for interval in intervals:
        pim = preintegrate(
            interval.imu,
            start_time=interval.left.t,
            end_time=interval.right.t,
            gyro_bias=gyro_bias,
            accel_bias=accel_bias,
            noise=noise,
        )
        r_w_start = rotation2(float(pose[2]))
        pose[:2] = pose[:2] + velocity * pim.dt + r_w_start @ pim.delta_p
        velocity = velocity + r_w_start @ pim.delta_v
        pose[2] = wrap_angle(float(pose[2] + pim.delta_theta))
        times.append(interval.right.t)
        poses.append(pose.copy())
        velocities.append(velocity.copy())
        covariance_traces.append(float(np.trace(pim.covariance)))

    return (
        BaselineResult(
            times=np.asarray(times, dtype=float),
            poses=np.asarray(poses, dtype=float),
            velocities=np.asarray(velocities, dtype=float),
            covariance_traces=np.asarray(covariance_traces, dtype=float),
        ),
        seq,
    )


def save_trajectory_plot(path: Path, result: BaselineResult, seq) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    ax.plot(seq.gt_poses[:, 0], seq.gt_poses[:, 1], color="#222222", linewidth=2.0, label="ground truth")
    ax.plot(result.poses[:, 0], result.poses[:, 1], color="#d95f02", linewidth=1.5, label="IMU only")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="二维 IMU 预积分纯惯性基线")
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "loop_seed0")
    parser.add_argument("--output", type=Path, default=here / "est_imu.tum")
    parser.add_argument("--plot", type=Path, default=here / "figures" / "inertial_trajectory.png")
    parser.add_argument("--experiments", type=Path, default=here / "experiments.csv")
    parser.add_argument("--initial-speed", type=float, default=1.0)
    parser.add_argument("--gyro-bias", type=float, default=0.0)
    parser.add_argument("--accel-bias-x", type=float, default=0.0)
    parser.add_argument("--accel-bias-y", type=float, default=0.0)
    parser.add_argument("--no-log", action="store_true", help="不追加 experiments.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = perf_counter()
    result, seq = estimate_inertial(
        args.data,
        initial_speed=args.initial_speed,
        gyro_bias=args.gyro_bias,
        accel_bias=(args.accel_bias_x, args.accel_bias_y),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_tum(args.output, result.times, result.poses)
    ate, rpe, map_error = evaluate(args.output, Path(args.data) / "gt.tum")
    elapsed = perf_counter() - started
    save_trajectory_plot(args.plot, result, seq)
    if not args.no_log:
        append_experiment(
            args.experiments,
            name="imu-preintegration-only",
            seed=int(seq.meta["seed"]),
            ate=ate,
            rpe=rpe,
            map_error=map_error,
            elapsed_s=elapsed,
            dataset=seq.meta["dataset"],
            note=(
                f"initial_speed={args.initial_speed:g}; gyro_bias={args.gyro_bias:g}; "
                f"accel_bias=({args.accel_bias_x:g},{args.accel_bias_y:g})"
            ),
        )
    print(f"frames={result.times.size}  ATE={ate:.3f} m  RPE={rpe:.3f} m  elapsed={elapsed:.3f} s")
    print(f"trajectory={args.output}")
    print(f"plot={args.plot}")


if __name__ == "__main__":
    main()
