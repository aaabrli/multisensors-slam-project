"""用实验 CSV 生成报告插图，无需重跑 SLAM。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib import patheffects
import numpy as np

from .landmark_study import PROJECT, SPACINGS

INK, GREY, GREEN, ORANGE, PURPLE = "#182B42", "#647487", "#007B75", "#C35611", "#724595"
FONTS = ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei", "Source Han Sans CN")
plt.rcParams.update({"font.family": next((f for f in FONTS if f in font_manager.get_font_names()), "sans-serif"),
                     "font.size": 11, "axes.unicode_minus": False,
                     "axes.edgecolor": "#C7D1DB", "text.color": INK, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.titlecolor": INK})


def data(root, stem):
    return np.genfromtxt(root / (stem + ".csv"), delimiter=",", names=True, ndmin=1)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#DFE6EB", linewidth=0.7)
    ax.tick_params(length=0, pad=6)


def figure_map(root, loop=False):
    stems = ("loop_trajectory", "loop_base_xy", "loop_tracks") if loop else ("trajectory", "landmarks_8m", "tracks")
    traj, pts, tracks = (data(root, s) for s in stems)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.9))
    fig.subplots_adjust(left=.07, right=.97, bottom=.13, top=.79, wspace=.16)
    name = "规则双圈" if loop else "E8"
    caption = ("圆角矩形轨迹    ·    内部 16 个网格点与外围 8 个路标    ·    噪声种子 0" if loop else
               "NTU VIRAL  eee_03  水平轨迹    ·    平台模拟相机    ·    原始网格间距 8 m    ·    噪声种子 0")
    fig.text(.065, .929, name + "   /   路标位置与单目视觉建图", size=21, weight="bold")
    fig.text(.066, .873, caption, color=GREY, size=12)
    for i, ax in enumerate(axes):
        grid(ax)
        ax.set_aspect("equal")
        ax.set(xlabel="x  (m)", ylabel="y  (m)")
        if loop:
            ax.set(xlim=(-3, 51), ylim=(-3, 51))
        else:
            ax.set(xlim=(-26, 14), ylim=(-16, 24))
            ax.set_xticks(np.arange(-24, 13, 6))
            ax.set_yticks(np.arange(-12, 23, 6))
        ax.plot(traj["gt_x"], traj["gt_y"], color=INK if not i else GREY,
                lw=1.8, label="参考轨迹", zorder=2)
        if i:
            ax.plot(traj["x"], traj["y"], color=GREEN, lw=1.65, label="估计轨迹")
            ax.scatter(tracks["x"], tracks["y"], color=PURPLE, edgecolors="white", linewidths=.6,
                       s=32, alpha=.82, zorder=3, label="估计地图点")
        else:
            ax.scatter(traj["gt_x"][0], traj["gt_y"][0], color=GREEN, s=76, marker="s",
                       edgecolors="white", label="起点", zorder=4)
        ax.scatter(pts["x"], pts["y"], marker="^", s=85, linewidths=.8, edgecolors="white",
                   color=ORANGE, zorder=5, label="路标真值")
        if not i:
            for p in pts:
                label = ax.annotate(f"{int(p['id']):02d}", (p["x"], p["y"]), (7, 5),
                                    textcoords="offset points", size=11, weight="bold", color="#923E0C")
                label.set_path_effects([patheffects.withStroke(linewidth=3, foreground="white")])
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=4, frameon=False,
                  columnspacing=1.0, handlelength=1.5, handletextpad=.4, fontsize=10)
    fig.text(.068, .028, f"左图编号与数据集一致。右图保留全部 {len(tracks)} 个估计点，同一路标在跟踪中断后可产生多个点。两图采用相同坐标系和比例。", color=GREY, size=11)
    fig.savefig(root / ("loop_map.png" if loop else "map.png"), dpi=170)
    plt.close(fig)


def comparison(root):
    runs = data(root, "runs")
    traj = data(root, "trajectory")
    fig = plt.figure(figsize=(13, 8.2))
    fig.text(.066, .93, "固定 15 个路标，改变网格间距", size=21, weight="bold")
    seeds = np.unique(runs["seed"])
    fig.text(.067, .877, f"同一水平轨迹与相机模型    /    每种布局 {len(seeds)} 次配对试验    /    橙色三角为模拟路标，灰线为参考轨迹", size=12, color=GREY)
    for i, s in enumerate(SPACINGS):
        pts = data(root, f"landmarks_{s}m")
        ax = fig.add_axes([.055 + .232*i, .532, .197, .265])
        ax.set_aspect("equal")
        ax.set(xlim=(-29, 16), ylim=(-18, 27), xticks=[], yticks=[])
        ax.plot(traj["gt_x"], traj["gt_y"], color=GREY, linewidth=1.25)
        ax.scatter(pts["x"], pts["y"], s=33, c=ORANGE, marker="^")
        ax.set_title(f"{s} m" + ("  ·  原布局" if s == 8 else ""), color=INK, fontsize=13, pad=8)
        ax.set_xlabel(f"平均每帧可见 {runs[runs['spacing_m']==s]['mean_visible'][0]:.2f} 个", fontsize=11)
    for i, (key, title, color) in enumerate([("map_rmse_m", "路标位置 RMSE", PURPLE), ("ate_m", "轨迹 ATE", GREEN)]):
        ax = fig.add_axes([.085 + .466*i, .135, .392, .251])
        grid(ax)
        ax.set_title(title + "  (m)", loc="left", fontsize=14, weight="bold", pad=12)
        ax.set_xticks(SPACINGS, [f"{s} m" for s in SPACINGS])
        values = []
        for s in SPACINGS:
            group = np.sort(runs[runs["spacing_m"] == s], order="seed")
            np.testing.assert_array_equal(group["seed"], seeds)
            values.append(group[key])
        values = np.array(values)
        for seed_vals in values.T:
            ax.plot(SPACINGS, seed_vals, color="#ABB9C8", alpha=.63, lw=.9, marker="o", ms=3)
        avg = np.mean(values, axis=1)
        ax.plot(SPACINGS, avg, color=color, lw=2.6, marker="o", ms=7)
        for s, v in zip(SPACINGS, avg):
            ax.annotate(f"{v:.2f}", (s, v), (0, 9), textcoords="offset points", color=color,
                        ha="center", weight="bold", bbox=dict(fc="white", ec="none", alpha=.85, pad=1))
        ax.set(xlim=(6.7, 10.3), ylim=(0, values.max()*1.17))
    fig.text(.068, .036, "横轴为网格间距。每条细线连接同一噪声种子下的结果，粗线和数字为均值。两项误差均越低越好。", size=11, color=GREY)
    fig.savefig(root / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "report" / "e8_landmarks")
    root = parser.parse_args().out
    figure_map(root)
    comparison(root)
