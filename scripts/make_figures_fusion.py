"""半仿真融合矩阵的图：修正前后 ATE、代表轨迹、位置误差与边际增益。

用法（仓库根目录）：
  py -3 -B scripts/make_figures_fusion.py

读 `log/fusion_matrix_semi_viral.json`、无噪声矩阵，以及
`track_fusion/runs/semi_viral_eee03/*.tum`。写出
`report/figures/fusion_semi_ate.png`、`fusion_semi_trajectories.png`、
`fusion_semi_errors.png`、`fusion_semi_margins.png`。
评分与平台 `evaluate_poses` 同口径：世界系位置 RMS，不做轨迹对齐。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]

# 修正前的半仿真矩阵：当时 IMU 纵向比力恒为 0，含 IMU 的组合崩溃。
BEFORE = {
    "wheel": 0.177558,
    "wheel+lidar": 0.0259652,
    "wheel+camera": 0.0366978,
    "wheel+lidar+camera": 0.048656,
    "imu+lidar": 67.7924,
    "imu+camera": 45.1254,
    "imu+lidar+camera": 62.4779,
    "wheel+imu+lidar": 58.3462,
    "wheel+imu+camera": 22.6475,
    "wheel+imu+lidar+camera": 57.9889,
}

SHOW = (
    ("imu+lidar", "#1f77b4"),
    ("wheel+lidar", "#2ca02c"),
    ("wheel+imu+lidar+camera", "#9467bd"),
    ("imu+camera", "#d62728"),
)


def read_tum(path):
    table = np.loadtxt(path)
    return table[:, 0], table[:, 1:4]


def scores(times, poses, gt_times, gt):
    x = np.interp(times, gt_times, gt[:, 0])
    y = np.interp(times, gt_times, gt[:, 1])
    error = np.linalg.norm(np.column_stack([x, y]) - poses[:, :2], axis=1)
    return float(np.sqrt((error ** 2).mean())), error


def path_length(xy):
    return float(np.linalg.norm(np.diff(xy[:, :2], axis=0), axis=1).sum())


def load_matrix(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {row["name"]: row for row in payload["rows"]}, payload


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="半仿真融合矩阵的图")
    parser.add_argument("--data", default=str(PROJECT / "data" / "semi_viral_eee03"))
    parser.add_argument("--runs", default=str(PROJECT / "track_fusion" / "runs" / "semi_viral_eee03"))
    parser.add_argument("--noisy", default=str(PROJECT / "log" / "fusion_matrix_semi_viral.json"))
    parser.add_argument("--ideal", default=str(PROJECT / "log" / "fusion_matrix_semi_viral_ideal.json"))
    parser.add_argument("--figures", default=str(PROJECT / "report" / "figures"))
    return parser.parse_args(argv)


def fig_ate(noisy, ideal, out_path):
    names = list(BEFORE)
    x = np.arange(len(names))
    width = 0.26
    figure, axis = plt.subplots(figsize=(10.4, 4.4))
    axis.bar(x - width, [BEFORE[name] for name in names], width, color="0.65", label="修正前")
    axis.bar(x, [noisy[name]["ate_m"] for name in names], width, color="#1f77b4", label="修正后，带噪声")
    axis.bar(x + width, [ideal[name]["ate_m"] for name in names], width, color="#2ca02c", label="修正后，无噪声")
    axis.axhline(0.021095, color="#ff7f0e", ls="--", lw=1.0, label="A 线 0.021 m")
    axis.set_yscale("log")
    axis.set_xticks(x)
    axis.set_xticklabels(names, rotation=28, ha="right", fontsize=8)
    axis.set_ylabel("ATE [m]")
    axis.set_title("半仿真融合：10 组组合的世界系 ATE（未对齐）", pad=10)
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    figure.tight_layout()
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def fig_trajectories(gt, lines, out_path):
    figure, axes = plt.subplots(2, 2, figsize=(8.8, 8.0))
    extent = [gt[:, :2]] + [line["poses"][:, :2] for line in lines]
    low = np.min([values.min(axis=0) for values in extent], axis=0)
    high = np.max([values.max(axis=0) for values in extent], axis=0)
    pad = 0.08 * max(float(high[0] - low[0]), float(high[1] - low[1]))
    for axis, line in zip(axes.ravel(), lines):
        axis.plot(gt[:, 0], gt[:, 1], color="0.6", lw=2.6, label="真值", zorder=2)
        axis.plot(line["poses"][:, 0], line["poses"][:, 1], color=line["colour"], lw=1.1,
                  label=line["name"], zorder=3)
        axis.plot(gt[0, 0], gt[0, 1], "ko", ms=4)
        axis.set_xlim(low[0] - pad, high[0] + pad)
        axis.set_ylim(low[1] - pad, high[1] + pad)
        axis.set_aspect("equal")
        axis.grid(alpha=0.3)
        axis.set_xlabel("x [m]")
        axis.set_ylabel("y [m]")
        axis.set_title(f"{line['name']}　ATE {line['ate']:.3f} m")
        axis.legend(fontsize=8, loc="upper left")
    figure.suptitle("半仿真融合：代表组合的水平投影（未对齐，同一坐标范围）")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def fig_errors(gt_times, gt, lines, out_path):
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    axis = axes[0]
    for line in lines:
        axis.plot(line["times"] - line["times"][0], line["error"], color=line["colour"], lw=1.0,
                  label=f"{line['name']}：{line['ate']:.3f} m")
    axis.set_xlabel("t [s]")
    axis.set_ylabel("位置误差 [m]")
    axis.set_title("位置误差（世界系，未对齐）")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)

    axis = axes[1]
    truth = path_length(gt)
    axis.plot(gt_times - gt_times[0],
              np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(gt[:, :2], axis=0), axis=1))]),
              "k--", lw=1.4, label=f"真值 {truth:.1f} m")
    for line in lines:
        length = path_length(line["poses"])
        axis.plot(line["times"] - line["times"][0],
                  np.concatenate([[0.0], np.cumsum(
                      np.linalg.norm(np.diff(line["poses"][:, :2], axis=0), axis=1))]),
                  color=line["colour"], lw=1.1,
                  label=f"{line['name']} {length:.1f} m")
    axis.set_xlabel("t [s]")
    axis.set_ylabel("累计路径长度 [m]")
    axis.set_title("累计路径长度")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    figure.suptitle("半仿真融合：代表组合的位置误差与累计路径")
    figure.tight_layout()
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def fig_margins(payload, out_path):
    items = payload["margins"]
    labels = [f"{item['base']}\n+{item['added']}" for item in items]
    gains = [item["gain_m"] for item in items]
    colours = ["#2ca02c" if gain >= 0 else "#d62728" for gain in gains]
    figure, axis = plt.subplots(figsize=(10.4, 4.6))
    axis.bar(np.arange(len(gains)), gains, color=colours)
    axis.axhline(0.0, color="0.2", lw=0.8)
    axis.set_xticks(np.arange(len(gains)))
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("ATE 减少量 [m]")
    axis.set_title("半仿真融合：加上一个传感器后的 ATE 变化（正值表示有帮助）")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(out_path, dpi=144)
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    gt_times, gt = read_tum(Path(args.data) / "gt.tum")
    noisy, noisy_payload = load_matrix(args.noisy)
    ideal, _ = load_matrix(args.ideal)
    lines = []
    for name, colour in SHOW:
        times, poses = read_tum(Path(args.runs) / f"{name}.tum")
        ate, error = scores(times, poses, gt_times, gt)
        lines.append({"name": name, "colour": colour, "times": times, "poses": poses,
                      "ate": ate, "error": error})
    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    fig_ate(noisy, ideal, figures / "fusion_semi_ate.png")
    fig_trajectories(gt, lines, figures / "fusion_semi_trajectories.png")
    fig_errors(gt_times, gt, lines, figures / "fusion_semi_errors.png")
    fig_margins(noisy_payload, figures / "fusion_semi_margins.png")
    print(f"写出 {figures / 'fusion_semi_ate.png'}")
    print(f"写出 {figures / 'fusion_semi_trajectories.png'}")
    print(f"写出 {figures / 'fusion_semi_errors.png'}")
    print(f"写出 {figures / 'fusion_semi_margins.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
