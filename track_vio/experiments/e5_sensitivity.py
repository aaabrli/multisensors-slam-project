"""E5：紧耦合VIO的IMU频率与常值零偏敏感性实验。"""
from __future__ import annotations

import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from slam_platform import evaluate, write_tum
from .experiment_output import plot_errors, save_figure, score_run
from ..tight_coupled import run_tight_vio


INJECTED_BIAS = np.array([0.01, 0.05, -0.03], dtype=float)  # [rad/s, m/s², m/s²]


def _case(data_path, output, *, name, imu_stride, injected_bias, mode, log, prepared=None):
    injected_bias = np.asarray(injected_bias, dtype=float)
    if mode == "known":
        assumed = injected_bias
        estimate = False
    elif mode == "estimate":
        assumed = np.zeros(3)
        estimate = True
    elif mode == "zero":
        assumed = np.zeros(3)
        estimate = False
    else:
        raise ValueError("mode必须是known、estimate或zero")
    started = perf_counter()
    result, sequence = run_tight_vio(
        data_path,
        prepared=prepared,
        imu_stride=imu_stride,
        gyro_bias=float(assumed[0]),
        accel_bias=assumed[1:3],
        injected_gyro_bias=float(injected_bias[0]),
        injected_accel_bias=injected_bias[1:3],
        estimate_bias=estimate,
    )
    metrics, curve = score_run(
        data_path, output, name, result, perf_counter() - started, sequence.meta["seed"],
        f"python -B -m track_vio.run_experiments; imu_stride={imu_stride}; "
        f"bias_mode={mode}; injected_bias={injected_bias.tolist()}", log=log,
    )
    local_path = output / f"{name}_local.tum"
    write_tum(local_path, result.times, result.local)
    local = evaluate(local_path, Path(data_path) / "gt.tum")
    final_bias = result.bias_history[-1] if len(result.bias_history) else assumed
    return {
        "name": name,
        "imu_hz": 100 // imu_stride,
        "mode": mode,
        "injected_bg": injected_bias[0],
        "injected_bax": injected_bias[1],
        "injected_bay": injected_bias[2],
        "estimated_bg": final_bias[0],
        "estimated_bax": final_bias[1],
        "estimated_bay": final_bias[2],
        "ate": metrics.ate,
        "rpe": metrics.rpe,
        "converged": sum(w.solve.converged for w in result.reports),
        "local_ate": local.ate,
        "local_rpe": local.rpe,
        "loop_mode": result.loop_mode,
        "loop_edges": result.loop_count,
        "graph_converged": int(result.graph_report.converged) if result.graph_report else "",
    }, curve


def run_e5(data_path, output_directory, *, log=None, report_dir=None):
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    cases = []
    for stride in (1, 2, 5):
        cases.append(
            _case(
                data_path, output_directory, log=log,
                name=f"frequency_{100 // stride}hz",
                imu_stride=stride,
                injected_bias=np.zeros(3),
                mode="known",
            )
        )
    for mode in ("zero", "known", "estimate"):
        cases.append(
            _case(
                data_path, output_directory, log=log,
                name=f"bias_{mode}",
                imu_stride=1,
                injected_bias=INJECTED_BIAS,
                mode=mode,
            )
        )

    rows, curves = zip(*cases)
    rows = list(rows)
    fields = list(rows[0])
    with (output_directory / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.9g}" if isinstance(value, float) else value
                             for key, value in row.items()})

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frequency_rows = rows[:3]
    bias_rows = rows[3:]
    hz = [row["imu_hz"] for row in frequency_rows]
    labels = ["uncorrected", "known", "estimated"]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.0), constrained_layout=True)
    for col, (group, ticks) in enumerate([(frequency_rows, [f"{f} Hz" for f in hz]),
                                         (bias_rows, labels)]):
        for ax, metric, title in zip(axes[:, col], ("ate", "rpe"), ("ATE (m)", "1 s RPE (m)")):
            for offset, key, color, label in [(-.1, "local_" + metric, "#bd5422", "Local VIO"),
                                              (.1, metric, "#00796d", "VIO + redetected loops")]:
                ax.scatter(np.arange(3) + offset, [row[key] for row in group],
                           s=48, label=label, color=color)
            if col:
                ax.set_yscale("log")
            else:
                ax.set_ylim(bottom=0)
            ax.set(xticks=range(3), xticklabels=ticks, ylabel=title, xlim=(-.5, 2.5))
            ax.grid(axis="y", alpha=.24)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1))
    save_figure(fig, output_directory, "sensitivity.png", report_dir, "c_e5_sensitivity.png")
    plt.close(fig)

    colors = ["#167c70", "#4059a5", "#c45716"]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.8), constrained_layout=True)
    plot_errors(axes[0], zip(curves[:3], [f"{f} Hz" for f in hz], colors))
    plot_errors(axes[1], zip(curves[3:], labels, [colors[2], *colors[:2]]))
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_yticks([0, 0.5, 1, 3, 10, 30, 100], ["0", "0.5", "1", "3", "10", "30", "100"])
    save_figure(fig, output_directory, "position_errors.png", report_dir, "c_e5_position_errors.png")
    plt.close(fig)
    return rows
