"""收集所有分组试验，绘制原始地图、布局和可见性对照图。"""
import argparse
import csv
from pathlib import Path
from shutil import copyfile

import numpy as np
from .layout_study import DATASETS, LAYOUTS, OUT, PROJECT, load_sequence, projections, write_csv
from .plot_landmarks import plt, INK, GREY, GREEN, ORANGE, grid, figure_map

NAMES = dict(zip(LAYOUTS, ["原布局", "等半径重排 A", "等半径重排 B", "等半径重排 C",
                          "集中在左半区", "水平窄带", "四簇聚集", "按视野布点"], strict=True))
TITLE = {"loop": "规则双圈", "e8": "E8 半仿真"}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def collect(root, n):
    parts = root / "parts"
    results, coords = [], []
    for dataset in DATASETS:
        for kind in LAYOUTS:
            rows = read(parts / f"{dataset}_{kind}_runs.csv")
            xy = read(parts / f"{dataset}_{kind}_xy.csv")
            assert [int(r["seed"]) for r in rows] == list(range(n)), (dataset, kind)
            assert all(r["dataset"] == dataset and r["layout"] == kind for r in rows + xy)
            assert len(xy) == int(rows[0]["count"])
            assert sum(int(p["frames"]) for p in xy) == int(rows[0]["observations"])
            rms = np.array([float(p["rms_m"]) for p in xy])
            np.testing.assert_allclose(np.sqrt(np.nanmean(rms**2)), float(rows[0]["map_rmse_m"]))
            results.extend(rows)
            coords.extend(xy)
    write_csv(root / "runs.csv", results)
    write_csv(root / "coordinates.csv", coords)
    for name in ["loop_tracks", "loop_trajectory", "loop_base_xy"]:
        copyfile(parts / (name + ".csv"), root / (name + ".csv"))


def subset(rows, dataset, kind):
    return [r for r in rows if r["dataset"] == dataset and r["layout"] == kind]


def vector(rows, key):
    return np.array([float(r[key]) for r in rows])


def summarize(root):
    runs = read(root / "runs.csv")
    stats = []
    for dataset in DATASETS:
        baseline = subset(runs, dataset, "base")
        for kind in LAYOUTS:
            records = subset(runs, dataset, kind)
            assert [r["seed"] for r in baseline] == [r["seed"] for r in records]
            row = dict(dataset=dataset, layout=kind, n=len(records))
            for key in ("map_rmse_m", "ate_m", "rpe_m", "vo_ate_m", "loops", "mapped", "within_2m_pct",
                        "mean_visible", "mean_shared", "empty", "sparse_pct", "longest_sparse_s", "mean_range_m"):
                a = vector(records, key)
                row[key] = a.mean()
                if key in ("map_rmse_m", "ate_m"):
                    row[key+"_sd"] = a.std(ddof=1) if len(a) > 1 else np.nan
                    row[key+"_median"] = np.median(a)
                    row[key+"_wins"] = int((a < vector(baseline, key)).sum())
            stats.append(row)
    write_csv(root / "summary.csv", stats)
    return stats


def layouts(root, dataset, stats, coords, seq):
    fig, axes = plt.subplots(2, 4, figsize=(14, 8.6))
    fig.subplots_adjust(left=.04, right=.96, wspace=.14, hspace=.50, top=.805, bottom=.113)
    n = stats[0]["n"]
    fig.text(.048, .93, f"{TITLE[dataset]}   /   同一条路线，{len(seq.gt_map)} 个路标的八种布局",
             fontsize=21, weight="bold")
    fig.text(.049, .87, f"灰线为参考轨迹，三角形为路标。各图使用相同坐标范围，下方标注 {n} 次运行的平均误差。", color=GREY, size=12)
    all_pts = np.array([(r["x"], r["y"]) for r in coords if r["dataset"] == dataset], float)
    lo, hi = all_pts.min(0)-2, all_pts.max(0)+2
    for ax, kind in zip(axes.flat, LAYOUTS, strict=True):
        pts = subset(coords, dataset, kind)
        stat = subset(stats, dataset, kind)[0]
        color = GREEN if kind == "coverage" else ORANGE
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[], aspect="equal")
        ax.plot(*seq.gt_poses[:, :2].T, color=GREY, lw=1.5)
        ax.scatter(vector(pts, "x"), vector(pts, "y"), marker="^", s=44, color=color,
                   edgecolor="white", linewidth=.55, zorder=3)
        ax.set_title(NAMES[kind], weight="bold", size=13, color=GREEN if kind=="coverage" else INK, pad=9)
        ax.set_xlabel(f"地图 {stat['map_rmse_m']:.2f} m    轨迹 {stat['ate_m']:.2f} m", fontsize=10.5, labelpad=7)
    fig.text(.048, .025, "地图误差按已建出路标等权计算 RMSE，轨迹误差为 ATE。重排 A、B、C 保持各点到原地图包围盒中心的距离。", size=11, color=GREY)
    fig.savefig(root / f"{dataset}_layouts.png", dpi=155)
    plt.close(fig)


def visibility(root, coords, stats):
    fig, axes = plt.subplots(3, 2, figsize=(13.6, 8), sharex="col", sharey=True)
    fig.subplots_adjust(left=.068, right=.965, wspace=.12, hspace=.59, top=.766, bottom=.145)
    fig.text(.065, .925, "沿途能看见多少个路标？", size=21, weight="bold")
    fig.text(.066, .868, "绿色为每帧可见数，橙色区域标出可见数不足 2 个的时段。每幅图列出最长连续时长。", color=GREY, size=12)
    for j, dataset in enumerate(DATASETS):
        seq = load_sequence(PROJECT / "data" / DATASETS[dataset])
        poses = seq.gt_poses[10::10]
        ts = seq.gt_times[10::10]
        layouts(root, dataset, stats, coords, seq)
        for i, kind in enumerate(["base", "west", "coverage"]):
            ax = axes[i, j]
            pts = subset(coords, dataset, kind)
            xy = np.column_stack([vector(pts, "x"), vector(pts, "y")])
            n = np.isfinite(projections(poses, xy)[:, :, 0]).sum(1)
            stat = subset(stats, dataset, kind)[0]
            np.testing.assert_allclose(n.mean(), stat["mean_visible"])
            grid(ax)
            ax.set_xlim(0, ts[-1])
            ax.fill_between(ts, 0, 1, where=n<2, step="mid", transform=ax.get_xaxis_transform(),
                            color="#F7C59C", alpha=.83)
            ax.step(ts, n, where="mid", color=GREEN, lw=1.3)
            ax.axhline(2, ls="--", lw=.85, color=GREY)
            ax.set_title(f"{TITLE[dataset]}   ·   {NAMES[kind]}", loc="left", size=12, weight="bold")
            ax.set_title(f"最长 {stat['longest_sparse_s']:.1f} 秒", loc="right", size=11, color=ORANGE)
            if j == 0:
                ax.set_ylabel("可见数")
            if i == 2:
                ax.set_xlabel("时间 (s)")
    axes[0,0].set_ylim(bottom=0)
    fig.text(.066, .031, "可见数由相机视场和量程决定。少于两个点用于标记观测稀疏时段，不能直接判定跟踪失败。", color=GREY)
    fig.savefig(root / "visibility.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--collect", action="store_true", help="从 parts 重新合并分组试验")
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.collect:
        collect(args.root, args.seeds)
    figure_map(args.root, loop=True)
    visibility(args.root, read(args.root / "coordinates.csv"), summarize(args.root))
