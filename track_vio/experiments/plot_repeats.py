"""从两份逐次实验表重绘图表，不重跑求解器。"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np

from . import RESULTS, CACHE, REPORT, PROJECT
from .repeat_seeds import SEEDS
from .experiment_output import save_figure

PAIRS = (("ba_off", "ba_on"), ("loop_off", "loop_redetect"))
TEAL, ORANGE, NAVY = "#00796d", "#bd5422", "#193653"


def read_runs(filename):
    with (RESULTS / filename).open(encoding="utf-8-sig") as f:
        return {(r["name"], int(r["seed"])): r for r in csv.DictReader(f)}


def values(runs, name, key):
    return np.array([float(runs[name, seed][key]) for seed in SEEDS])


def log_axis(ax, ticks):
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{x:g}" for x in ticks])
    ax.yaxis.set_minor_locator(ticker.NullLocator())


def comparisons(paired, cn):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5), layout="constrained", sharey="col")
    for j, (first, second) in enumerate(PAIRS):
        title = (["局部 BA", "各自在局部轨迹上检测回环"] if cn else ["Local BA", "Redetected loops"])[j]
        for k, metric in enumerate(("ate", "rpe")):
            ax = axes[j, k]
            a, b = [values(paired, name, metric) for name in (first, second)]
            ax.vlines(SEEDS, a, b, color="#bbc9d2", lw=2.3)
            ax.scatter(SEEDS, a, color=ORANGE, label="关闭 IMU" if cn else "IMU off", s=38, zorder=3)
            ax.scatter(SEEDS, b, color=TEAL, label="开启 IMU" if cn else "IMU on",
                       marker="D", s=32, zorder=3)
            if not k:
                ax.set_title(title, loc="left", fontsize=13, color=NAVY, pad=10)
            else:
                ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
            if j:
                ax.set_xlabel("随机种子" if cn else "Seed")
            ax.set(xticks=list(SEEDS), ylabel="ATE (m)" if not k else "1 s RPE (m)")
            ax.margins(x=.06, y=.10)
            ax.set_ylim(0, 5 if not k else .215)
    save_figure(fig, CACHE, "paired.png", REPORT, "c_e4_paired.png")
    plt.close(fig)


def baseline_errors(cn):
    from slam_platform import read_tum
    from slam_platform.metrics import interpolate_poses

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.4, 6.0), layout="constrained")
    gt = read_tum(PROJECT / "data" / "loop_seed0" / "gt.tum")
    with np.load(CACHE / "seed0.npz") as data:
        ts = data["times"]
        truth = interpolate_poses(*gt, ts)
        labels = (["局部 BA", "局部 BA + IMU", "视觉 BA + 回环", "VIO + 自主回环"]
                  if cn else ["BA", "BA + IMU", "BA + loop", "VIO + redetected loops"])
        for ax, names, texts in [(axes[0], PAIRS[0], labels[:2]),
                                 (axes[1], PAIRS[1], labels[2:])]:
            for i, (name, label) in enumerate(zip(names, texts, strict=True)):
                error = np.linalg.norm(data[name][:, :2] - truth[:, :2], axis=1)
                ax.plot(ts, error, color=(ORANGE, TEAL)[i], lw=1.35, label=label)
            ax.set(ylabel="位置误差 (m)" if cn else "Position error (m)", xlim=(0, ts[-1]))
            ax.set_ylim(bottom=0)
            ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=3)
    axes[1].set_xlabel("时间 (s)" if cn else "Time (s)")
    save_figure(fig, CACHE, "errors.png", REPORT, "c_e4_ba_errors.png")
    plt.close(fig)


def loop_comparison(paired, cn):
    """比较同一局部解上的三种回环策略。"""
    from slam_platform import read_tum
    from slam_platform.metrics import interpolate_poses

    fig = plt.figure(figsize=(10.2, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    top = fig.add_subplot(grid[0, :])
    axes = [fig.add_subplot(grid[1, j]) for j in range(2)]
    names = ("ba_on", "loop_on", "loop_redetect")
    labels = ["无回环", "固定回环", "自主检测回环"] if cn else ["No loops", "Fixed loops", "Redetected loops"]
    runs = paired
    gt = read_tum(PROJECT / "data" / "loop_seed0" / "gt.tum")
    with np.load(CACHE / "seed0.npz") as data:
        ts = data["times"]
        truth = interpolate_poses(*gt, ts)
        for i, (name, color, label) in enumerate(zip(names, (NAVY, ORANGE, TEAL), labels)):
            err = np.linalg.norm(data[name][:, :2] - truth[:, :2], axis=1)
            top.plot(ts, err, label=label, color=color, lw=1.55)
            seeds = np.arange(20)
            for ax, metric in zip(axes, ("ate", "rpe")):
                y = [float(runs[name, seed][metric]) for seed in seeds]
                ax.scatter(seeds + (i-1)*.22, y, marker=("o", "s", "D")[i],
                           s=20, color=color)
    top.set(xlim=(0, ts[-1]), ylim=(0, None), xlabel="时间 (s)" if cn else "Time (s)",
            ylabel="位置误差 (m)" if cn else "Position error (m)")
    top.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=3)
    for ax, title in zip(axes, ("ATE (m)", "1 s RPE (m)")):
        ax.set(xticks=seeds, xlabel="随机种子" if cn else "Seed", ylabel=title, ylim=(0, None))
        ax.tick_params(axis="x", labelsize=9)
        ax.axvline(9.5, color="#bbc9d2", lw=1, ls="--")
    save_figure(fig, CACHE, "loops.png", REPORT, "c_e4_loops.png")
    plt.close(fig)


def frame_effect(runs, cn):
    """以相同的关键帧对照两种帧间恢复方式。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4), layout="constrained")
    labels = ["视觉修正", "IMU 传播与端点修正"] if cn else ["Visual correction", "IMU + endpoints"]
    for ax, metric, label in zip(axes, ("key_rpe", "mid_rpe"),
                                 ["关键帧对", "中间帧对"] if cn else ["Keyframes", "Intermediate frames"]):
        for name, marker, color, caption in zip(("interpolated", "loop_on"), ("o", "D"),
                                                (ORANGE, TEAL), labels):
            y = values(runs, name, metric) * 1000
            ax.plot(list(SEEDS), y, marker=marker, lw=1.5, color=color, label=caption,
                    ms=8 if marker == "o" else 4, mfc="white" if marker == "o" else color)
        ax.set(xticks=list(SEEDS), ylabel="1 s RPE (mm)", ylim=(0, 132),
               xlabel="随机种子" if cn else "Seed")
        ax.set_title(label, loc="left", color=NAVY, pad=9)
    axes[0].legend(frameon=False, loc="upper left")
    save_figure(fig, CACHE, "frames.png", REPORT, "c_e4_frames.png")
    plt.close(fig)


def sensitivity(repeat, cn):
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.5), layout="constrained")
    groups = [
        (["frequency_20hz", "frequency_50hz", "frequency_100hz"], ["20 Hz", "50 Hz", "100 Hz"]),
        (["bias_zero", "bias_estimate", "bias_known"],
         ["不补偿", "离线估计", "已知零偏"] if cn else ["Uncorrected", "Estimated", "Known"]),
    ]
    for j, (names, labels) in enumerate(groups):
        for k, metric in enumerate(("ate", "rpe")):
            ax = axes[j, k]
            data = np.array([values(repeat, name, metric) for name in names])
            color = TEAL if not j else NAVY
            ax.plot(range(3), data, "o-", lw=1, ms=3.8, color="#8aa4b5", alpha=.6)
            ax.plot(range(3), data.mean(axis=1), "D-", lw=2.4, ms=6, color=color)
            ax.set(xticks=range(3), xticklabels=labels, ylabel="ATE (m)" if not k else "1 s RPE (m)")
            if j:
                log_axis(ax, [0.1, 0.3, 1, 3, 10, 20] if not k else [0.01, 0.02, 0.05, 0.1, 0.3, 0.5])
            ax.margins(x=.13, y=.10)
    save_figure(fig, CACHE, "sensitivity.png", REPORT, "c_e5_repeats.png")
    plt.close(fig)


def main():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    with plt.rc_context({"font.family": font or "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bac6cf", "axes.grid": True,
                         "axes.grid.axis": "y", "axes.axisbelow": True, "grid.alpha": .24,
                         "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY}):
        repeat = read_runs("e5_runs.csv")
        paired = read_runs("e4_runs.csv")
        comparisons(paired, font)
        loop_comparison(paired, font)
        frame_effect(paired, font)
        baseline_errors(font)
        sensitivity(repeat, font)


if __name__ == "__main__":
    main()
