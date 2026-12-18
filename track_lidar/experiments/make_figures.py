"""A 线的图表与一致性分析：读 `--dump` 的 npz，产出 report/figures/a_*.png 与一张总表。

用法（仓库根目录）：
  py -3 -B -m track_lidar.experiments.make_figures --dumps-dir track_lidar --figures report/figures

脚本只做评估侧的事：真值插值、关联 id 映射、地图匹配、NEES 序列。估计器不导入本模块
（docs/接口文档 §5），所以“估计器不看关联真值”这条约束不被破坏。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..audit import (coverage_interval, map_error_matched, match_ids_to_gt,  # noqa: E402
                     nees_series, remap_ids)
from ..platform_link import score_associations  # noqa: E402

try:  # 平台内部的插值函数，评估口径与 platform.evaluate_poses 完全一致
    from slam_platform.metrics import interpolate_poses  # type: ignore
except Exception:  # pragma: no cover
    interpolate_poses = None

DATA_DIR = Path("data/loop_seed0")
IDEAL_DIR = Path("data/loop_seed0_ideal")


def load_dump(path):
    """读一个 --dump 的 npz；缺字段时补空数组，方便老 dump 也能画。"""
    with np.load(path, allow_pickle=True) as f:
        out = {k: f[k] for k in f.files}
    out.setdefault("lm_ids", np.zeros(0, dtype=int))
    out.setdefault("lm_xy", np.zeros((0, 2), dtype=float))
    out["name"] = Path(path).stem.replace("dump_", "")
    return out


def gt_on(times, gt_times, gt_poses):
    return interpolate_poses(gt_times, gt_poses, np.asarray(times, dtype=float))


def position_error(dump):
    """逐时刻位置误差（米），没插到真值的时刻给 nan。"""
    gt = gt_on(dump["times"], dump["gt_times"], dump["gt_poses"])
    err = np.linalg.norm(dump["poses"][:, :2] - gt[:, :2], axis=1)
    err[~np.isfinite(gt[:, 0])] = np.nan
    return err


def association_scores(dump, data_dir=DATA_DIR):
    """用 dump 里的 per-event id 与真值序列重算 precision/recall。"""
    mapping = match_ids_to_gt(dump["lm_ids"], dump["lm_xy"], dump["gt_map"])
    remapped = remap_ids(dump["ids"], mapping)
    return score_associations(remapped, Path(data_dir))


def read_experiments(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(row)
    return rows


def fmt(row, key="ATE_m"):
    try:
        return f"{float(row[key]):.4f}"
    except (KeyError, TypeError, ValueError):
        return "n/a"


def fig_trajectories(dumps, out_path):
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    gt = dumps[0]
    ax.plot(gt["gt_poses"][:, 0], gt["gt_poses"][:, 1], "k-", lw=1.6, label="真值")
    ax.plot(gt["gt_map"][:, 0], gt["gt_map"][:, 1], "ks", ms=4, label="真值路标")
    style = {"E1-odom": ("#888888", "--"), "E1-ekf-nn": ("#1f77b4", "-"),
             "E2-ekf-jcbb": ("#d62728", "-"), "E1-graph-ekf": ("#2ca02c", "-"),
             "E1-graph-odom": ("#9467bd", "--")}
    for d in dumps:
        color, ls = style.get(d["name"], ("#bbbbbb", ":"))
        ax.plot(d["poses"][:, 0], d["poses"][:, 1], color=color, ls=ls, lw=1.2,
                label=d["name"])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("A 线：轨迹对比（data/loop_seed0，种子 0）")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def fig_position_errors(dumps, out_path):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    for d in dumps:
        ax.plot(d["times"], position_error(d), lw=1.0, label=d["name"])
    ax.set_xlabel("t [s]")
    ax.set_ylabel("位置误差 [m]")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_title("A 线：位置误差随时间")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def fig_ate_rpe(bars, out_path, title="A 线：E1 消融（ATE / RPE）"):
    """bars: list[(label, ate, rpe)]"""
    labels = [b[0] for b in bars]
    ate = [b[1] for b in bars]
    rpe = [b[2] for b in bars]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    ax.bar(x - 0.2, ate, 0.4, label="ATE [m]", color="#1f77b4")
    ax.bar(x + 0.2, rpe, 0.4, label="RPE [m]", color="#ff7f0e")
    for xi, v in zip(x - 0.2, ate):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    for xi, v in zip(x + 0.2, rpe):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("误差 [m]（对数轴）")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def fig_association(rows, out_path):
    """rows: list[(label, ate, rpe, precision, recall)]"""
    labels = [r[0] for r in rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(x - 0.2, [r[3] * 100 for r in rows], 0.4, label="precision [%]", color="#2ca02c")
    ax.bar(x + 0.2, [r[4] * 100 for r in rows], 0.4, label="recall [%]", color="#9467bd")
    for xi, r in zip(x - 0.2, rows):
        ax.text(xi, r[3] * 100, f"{r[3]*100:.1f}", ha="center", va="bottom", fontsize=7)
    for xi, r in zip(x + 0.2, rows):
        ax.text(xi, r[4] * 100, f"{r[4]*100:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("关联 [%]")
    ax2 = ax.twinx()
    ax2.plot(x, [r[1] for r in rows], "o-", color="#d62728", label="ATE [m]")
    ax2.set_ylabel("ATE [m]", color="#d62728")
    ax2.tick_params(axis="y", colors="#d62728")
    ax.set_title("A 线：E2 关联门限 vs JCBB（关联质量与轨迹误差）")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def fig_nees(dumps, out_path):
    lo, hi = coverage_interval(3, 0.95)
    colors = {"E1-ekf-nn": "#1f77b4", "E2-ekf-jcbb": "#d62728"}
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    out = {}
    for dump in dumps:
        ts, vals = nees_series(dump["times"], dump["poses"], dump["covs"],
                               dump["gt_times"], dump["gt_poses"])
        inside = float(np.mean((vals >= lo) & (vals <= hi)))
        name = dump["name"]
        ax.plot(ts, vals, lw=0.8, color=colors.get(name, "#888888"),
                label=f"{name}（均值 {np.mean(vals):.2f}）")
        out[name] = {"n": int(vals.shape[0]), "mean": float(np.mean(vals)),
                     "median": float(np.median(vals)), "coverage95": inside,
                     "lo": lo, "hi": hi}
    ax.axhline(3.0, color="#2ca02c", ls="-", lw=1.0, label="期望值 3（一致时）")
    ax.axhline(hi, color="#d62728", ls="--", lw=1.0, label="95% 上界 9.348")
    ax.axhline(lo, color="#d62728", ls="--", lw=1.0, label="95% 下界 0.216")
    ax.set_yscale("log")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("NEES")
    ax.set_title("A 线：E3 一致性（机器人位姿 NEES，自由度 3，期望值 3）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)
    return out


def fig_map(dumps, out_path):
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    gt = dumps[0]
    ax.plot(gt["gt_map"][:, 0], gt["gt_map"][:, 1], "ks", ms=7, label="真值路标")
    for d in dumps:
        if d["lm_xy"].shape[0] == 0:
            continue
        mapping = match_ids_to_gt(d["lm_ids"], d["lm_xy"], d["gt_map"])
        matched = np.array([int(lid) in mapping for lid in d["lm_ids"]], dtype=bool)
        ax.scatter(d["lm_xy"][matched, 0], d["lm_xy"][matched, 1], s=36, marker="o",
                   facecolors="none", edgecolors="#2ca02c", label=f"{d['name']} 匹配上的地标")
        if (~matched).any():
            ax.scatter(d["lm_xy"][~matched, 0], d["lm_xy"][~matched, 1], s=36, marker="x",
                       color="#d62728", label=f"{d['name']} 未匹配的地标")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("A 线：估计地标与真值地图（1 m 门限一对一匹配）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def fig_e6(rows, out_path):
    """rows: list[(label, ate, rpe, source)]"""
    labels = [r[0] for r in rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.0, 4.5))
    colors = {"A": "#1f77b4", "B": "#2ca02c", "C": "#d62728"}
    ax.bar(x, [r[1] for r in rows], 0.55,
           color=[colors.get(r[3], "#888888") for r in rows])
    for xi, r in zip(x, rows):
        ax.text(xi, r[1], f"{r[1]:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r[0]}\n({r[3]})" for r in rows], fontsize=8,
                       rotation=18, ha="right", rotation_mode="anchor")
    ax.set_yscale("log")
    ax.set_ylabel("ATE [m]（对数轴）")
    ax.set_title("E6 传感器组合消融（loop_seed0，种子 0；A 协调，B/C 数据取自各自 experiments.csv）")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description="A 线图表与一致性分析")
    p.add_argument("--dumps-dir", default="track_lidar")
    p.add_argument("--figures", default="report/figures")
    p.add_argument("--data", default=str(DATA_DIR))
    p.add_argument("--a-csv", default="track_lidar/experiments.csv")
    p.add_argument("--b-csv", default="track_visual/experiments.csv")
    p.add_argument("--c-csv", default="track_vio/experiments.csv")
    args = p.parse_args(argv)

    dumps_dir = Path(args.dumps_dir)
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)

    wanted = ["E1-odom", "E1-ekf-nn", "E2-ekf-jcbb", "E1-graph-ekf", "E1-graph-odom",
              "E6-ekf-cam", "E1-odom-ideal"]
    dumps = []
    for name in wanted:
        path = dumps_dir / f"dump_{name}.npz"
        if path.exists():
            dumps.append(load_dump(path))
        else:
            print(f"[skip] 缺 {path}")
    if not dumps:
        print("没有任何 dump，先跑 run_slam --dump")
        return 1
    by_name = {d["name"]: d for d in dumps}

    a_rows = read_experiments(args.a_csv)
    print("\n## A 线实验表（log/experiments_a.csv）")
    print("| 实验 | 数据集 | ATE [m] | RPE [m] | 地图误差 [m] | 耗时 [s] |")
    print("|---|---|---|---|---|---|")
    for row in a_rows:
        print(f"| {row.get('实验名','')} | {row.get('数据集','')} | {fmt(row)} | "
              f"{fmt(row,'RPE_m')} | {fmt(row,'地图误差_m')} | {fmt(row,'耗时_s')} |")

    # E1：三档对照（有噪声）
    e1 = []
    for name, label in [("E1-odom", "纯轮速里程计"), ("E1-ekf-nn", "EKF-SLAM (NN)"),
                        ("E2-ekf-jcbb", "EKF-SLAM (JCBB)"), ("E1-graph-ekf", "EKF 基座 + 位姿图回环（NN）"),
                        ("E1-graph-odom", "里程计基座 + 位姿图回环（NN）")]:
        d = by_name.get(name)
        if d is None:
            continue
        err = position_error(d)
        mapping = match_ids_to_gt(d["lm_ids"], d["lm_xy"], d["gt_map"])
        rmse, n_match = (map_error_matched(d["lm_ids"], d["lm_xy"], d["gt_map"])
                         if d["lm_ids"].size else (float("nan"), 0))
        try:
            precision, recall = association_scores(d, args.data)
        except Exception as exc:  # pragma: no cover
            precision, recall = float("nan"), float("nan")
            print(f"[warn] {name} 关联评分失败: {exc}")
        ate = float(np.sqrt(np.nanmean(np.square(err))))
        e1.append({"name": name, "label": label, "ate": ate, "rpe": float("nan"),
                   "precision": precision, "recall": recall, "map": rmse,
                   "n_match": n_match, "n_lm": int(d["lm_ids"].size),
                   "max_err": float(np.nanmax(err)) if np.isfinite(err).any() else float("nan")})

    # ATE/RPE 以实验表为准（口径是平台的 evaluate_poses）
    table = {r.get("实验名", ""): r for r in a_rows}
    for item in e1:
        row = table.get(item["name"])
        if row:
            item["rpe"] = float(row["RPE_m"])

    print("\n| 里程计 | ATE [m] | RPE [m] | 地图误差 [m] | 匹配路标 | 关联 P | 关联 R |")
    print("|---|---|---|---|---|---|---|")
    for item in e1:
        print(f"| {item['label']} | {item['ate']:.4f} | {item['rpe']:.4f} | {item['map']:.4f} | "
              f"{item['n_match']}/{item['n_lm']} | {item['precision']:.4f} | {item['recall']:.4f} |")

    # E3：一致性
    e3 = {}
    nees_names = [n for n in ("E1-ekf-nn", "E2-ekf-jcbb") if n in by_name]
    if nees_names:
        e3 = fig_nees([by_name[n] for n in nees_names], figures / "a_nees.png")
        for name in nees_names:
            row = e3[name]
            print(f"\nE3 NEES（{name}）：n={row['n']} 均值={row['mean']:.3f} "
                  f"中位数={row['median']:.3f} 95% 覆盖率={row['coverage95']*100:.1f}%"
                  f"（区间 {row['lo']:.4f}–{row['hi']:.4f}）")

    # 图
    noisy = [d for d in dumps if "ideal" not in d["name"]]
    fig_trajectories(noisy, figures / "a_trajectories.png")
    fig_position_errors(noisy, figures / "a_position_errors.png")
    fig_ate_rpe([(i["label"], i["ate"], i["rpe"]) for i in e1 if np.isfinite(i["rpe"])],
                figures / "a_e1_ate_rpe.png")
    fig_association([(i["label"], i["ate"], i["rpe"], i["precision"], i["recall"])
                     for i in e1 if np.isfinite(i["precision"])],
                    figures / "a_e2_association.png")
    fig_map([d for d in noisy if d["name"] in ("E2-ekf-jcbb", "E1-graph-ekf")],
            figures / "a_map.png")

    # E6 传感器组合（A 的合成 + B/C 各自 experiments.csv）
    b_rows = read_experiments(args.b_csv)
    c_rows = read_experiments(args.c_csv)
    e6 = []
    for item in e1:
        if item["name"] == "E1-graph-ekf":
            e6.append(("轮速+激光+回环", item["ate"], item["rpe"], "A"))
        elif item["name"] == "E1-ekf-nn":
            e6.append(("轮速+激光", item["ate"], item["rpe"], "A"))
        elif item["name"] == "E1-odom":
            e6.append(("仅轮速", item["ate"], item["rpe"], "A"))
    cam = by_name.get("E6-ekf-cam")
    if cam is not None:
        row = table.get("E6-ekf-cam")
        e6.insert(2, ("轮速+激光+相机", float(row["ATE_m"]), float(row["RPE_m"]), "A"))
    for rows, source, label, pattern in [
        (b_rows, "B", "仅相机（视觉里程计）", "odometry"),
        (b_rows, "B", "相机+回环（BA+位姿图）", "ba_loop"),
        (c_rows, "C", "相机+IMU（VIO 主线）", "known-bias"),
    ]:
        hit = next((r for r in rows if pattern in r.get("实验名", "")
                    and r.get("数据集", "") == "loop_seed0"), None)
        if hit is None:
            hit = next((r for r in rows if pattern in r.get("实验名", "")), None)
        if hit is not None:
            e6.append((label, float(hit["ATE_m"]), float(hit["RPE_m"]), source))
        else:
            print(f"[warn] 没在 {source} 的表里找到 {pattern}")
    print("\n| 传感器组合 | ATE [m] | RPE [m] | 来源 |")
    print("|---|---|---|---|")
    for label, ate, rpe, source in e6:
        print(f"| {label} | {ate:.4f} | {rpe:.4f} | {source} |")
    fig_e6(e6, figures / "a_e6_sensors.png")

    for name, path in [
        ("a_trajectories.png", figures / "a_trajectories.png"),
        ("a_position_errors.png", figures / "a_position_errors.png"),
        ("a_e1_ate_rpe.png", figures / "a_e1_ate_rpe.png"),
        ("a_e2_association.png", figures / "a_e2_association.png"),
        ("a_nees.png", figures / "a_nees.png"),
        ("a_map.png", figures / "a_map.png"),
        ("a_e6_sensors.png", figures / "a_e6_sensors.png"),
    ]:
        print(f"[fig] {name}: {'ok' if path.exists() else '缺'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
