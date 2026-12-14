"""复现 B 方向共享仿真消融。轨迹落盘后才读取真值并评分。"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .camera_data import PROJECT, load_sequence
from .planar_geometry import relative
from .run_slam import run_slam
from slam_platform import append_experiment, evaluate, read_tum, write_tum


MODES = (
    ("odometry", False, False, "#D55E00"),
    ("local_ba", True, False, "#0072B2"),
    ("ba_loop", True, True, "#009E73"),
)


@dataclass
class Trial:
    name: str
    timeline: np.ndarray
    truth: np.ndarray
    estimate: np.ndarray
    errors: np.ndarray
    elapsed: float
    stats: dict


def _body_steps(poses, left, right):
    dx, dy = (poses[right, :2] - poses[left, :2]).T
    c, s = np.cos(poses[left, 2]), np.sin(poses[left, 2])
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy))


def independently_check_metrics(times, estimated, truth, metrics):
    """同在采样网格上时，向量化复核位置 RMSE 及 1 s 相对位移。"""
    left = np.arange(len(times))
    right = np.searchsorted(times, times + 1.0 - 1e-9)
    valid = right < len(times)
    left, right = left[valid], right[valid]
    valid = np.abs(times[right] - times[left] - 1.0) < 1e-8
    left, right = left[valid], right[valid]
    rpe_delta = _body_steps(estimated, left, right) - _body_steps(truth, left, right)
    ate = np.sqrt(np.mean(np.sum((estimated[:, :2] - truth[:, :2])**2, axis=1)))
    rpe = np.sqrt(np.mean(np.sum(rpe_delta**2, axis=1)))
    np.testing.assert_allclose([ate, rpe], [metrics.ate, metrics.rpe], atol=1e-9, rtol=1e-9)


def run_trial(path, name, ba, loop, trajectory, csv_path, date):
    started = perf_counter()
    estimate = run_slam(path, use_ba=ba, use_loop=loop)
    elapsed = perf_counter() - started
    write_tum(trajectory, estimate.times, estimate.poses)
    metrics = evaluate(trajectory, path / "gt.tum")
    times, poses = read_tum(trajectory)
    truth_times, truth_poses = read_tum(path / "gt.tum")
    indices = np.searchsorted(truth_times, times - 1e-9)
    np.testing.assert_allclose(truth_times[indices], times, atol=1e-9, rtol=0)
    truth = truth_poses[indices]
    independently_check_metrics(times, poses, truth, metrics)
    errors = np.linalg.norm(poses[:, :2] - truth[:, :2], axis=1)
    graph = estimate.graph_report
    example_loops = []
    for edge in estimate.loop_edges:
        a, b = estimate.loop_nodes[[edge.first, edge.second]]
        true_delta = relative(truth[a], truth[b])
        example_loops.append({
            "times": [float(times[a]), float(times[b])],
            "inliers": edge.inliers, "geometry_rms_m": edge.error_m,
            "translation_error_m": float(np.linalg.norm(edge.delta[:2] - true_delta[:2])),
        })
    append_experiment(
        csv_path, name=name, seed=int(load_sequence(path).meta["seed"]),
        ate=metrics.ate, rpe=metrics.rpe, elapsed_s=elapsed, dataset=path.name, when=date,
        note=(f"python -m track_visual.run_experiments; BA={int(ba)}; loop={int(loop)}; "
              "45 px association gate; 0.5 s BA keyframe interval; 15 keyframes per window"),
    )
    worst = int(np.argmax(errors))
    stats = {
        "sequence": path.name, "mode": name, "ate_m": metrics.ate, "rpe_m": metrics.rpe,
        "elapsed_s": elapsed, "poses": len(times), "landmarks": len(estimate.landmarks),
        "no_metric_update_frames": estimate.prediction_only_frames,
        "max_position_error_m": float(errors[worst]), "max_error_t": float(times[worst]),
        "ba_windows": len(estimate.reports), "loops": example_loops,
        "graph_chi2": None if graph is None else [graph.chi2_before, graph.chi2_after],
    }
    return Trial(name, times, truth, poses, errors, elapsed, stats)


def plot_trials(results, figures):
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    for axis, (sequence, trials) in zip(axes, results.items(), strict=True):
        axis.plot(*trials[0].truth[:, :2].T, "--", color="#242424", label="Ground truth")
        for trial, (_, _, _, color) in zip(trials, MODES, strict=True):
            axis.plot(*trial.estimate[:, :2].T, color=color, lw=1.1, label=trial.name)
        axis.set(title=sequence, xlabel="World x (m)", ylabel="World y (m)", aspect="equal")
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    fig.savefig(figures / "b_visual_trajectories.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), layout="constrained", sharex=True)
    for axis, (sequence, trials) in zip(axes, results.items(), strict=True):
        for trial, (_, _, _, color) in zip(trials, MODES, strict=True):
            axis.plot(trial.timeline, trial.errors, color=color, lw=1.1, label=trial.name)
        axis.set(title=sequence, ylabel="Position error (m)")
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(figures / "b_visual_position_errors.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "track_visual")
    parser.add_argument("--figures", type=Path, default=PROJECT / "report" / "figures")
    parser.add_argument("--date", help="实验记录日期，默认使用本机日期")
    args = parser.parse_args()
    results = {}
    with TemporaryDirectory() as temp:
        for sequence in ("loop_seed0_ideal", "loop_seed0"):
            path = PROJECT / "data" / sequence
            results[sequence] = []
            for name, ba, loop, _ in MODES:
                trajectory = (args.out / "est.tum" if sequence == "loop_seed0" and loop
                              else Path(temp) / "trial.tum")
                trial = run_trial(path, name, ba, loop, trajectory, args.out / "experiments.csv", args.date)
                print(json.dumps(trial.stats), flush=True)
                results[sequence].append(trial)
    plot_trials(results, args.figures)


if __name__ == "__main__":
    main()
