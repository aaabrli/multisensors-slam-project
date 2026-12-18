"""E4/E5 共用的轨迹评分、位置误差曲线与实验记录。"""
import csv
from pathlib import Path
import sys

import numpy as np

from slam_platform import append_experiment, evaluate, read_tum, write_tum
from slam_platform.metrics import interpolate_poses


def save_windows(path, result):
    """单独记录观测覆盖、停止判据与代价，避免用收敛标志代替定位精度。"""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_s", "end_s", "visual_factors", "landmarks", "iterations",
                         "converged", "cost_before", "cost_after"])
        for w in result.reports:
            writer.writerow([result.times[w.begin], result.times[w.end - 1], w.visual_factors,
                             w.landmarks, w.solve.iters, int(w.solve.converged),
                             w.solve.chi2_before, w.solve.chi2_after])


def score_run(data, output, name, result, elapsed, seed, note, *, log=None):
    """按平台落盘精度评分。各方法保留自己的时间戳，真值插值到估计时刻。"""
    path = output / f"{name}.tum"
    gt = Path(data) / "gt.tum"
    write_tum(path, result.times, result.poses)
    metrics = evaluate(path, gt)
    times, poses = read_tum(path)
    truth = interpolate_poses(*read_tum(gt), times)
    errors = np.linalg.norm(poses[:, :2] - truth[:, :2], axis=1)
    if hasattr(result, "bias_history"):
        save_windows(output / f"{name}_windows.csv", result)
        count = sum(w.solve.converged for w in result.reports)
        visual = sum(w.visual_factors > 0 for w in result.reports)
        note += (f"; dense_vio; step_s=0.5; window=15; advance=6; iterations={result.iterations}"
                 f"; initial_speed=1; loop_mode={result.loop_mode}; loop_edges={result.loop_count}; cubic_endpoint"
                 f"; visual={visual}; converged={count}/{len(result.reports)}")
    if log is not None:
        append_experiment(
            log, name=name, dataset=Path(data).name, seed=seed,
            ate=metrics.ate, rpe=metrics.rpe, elapsed_s=elapsed,
            note=f"{note}; python={sys.version.split()[0]}; numpy={np.__version__}",
        )
    return metrics, (times, errors)


def plot_errors(ax, lines):
    for (times, errors), label, color in lines:
        ax.plot(times, errors, lw=1.35, color=color, label=label)
    ax.set(xlabel="Time (s)", ylabel="Position error (m)")
    ax.set_ylim(bottom=0)
    ax.margins(x=0)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1))


def save_figure(fig, output, filename, report_dir, report_name):
    path = report_dir / report_name if report_dir is not None else output / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
