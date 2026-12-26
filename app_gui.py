"""
共享平台的简单可视化：路标、真值轨迹、当前激光/相机观测，可播放。

运行（在 SLAM_Project 根目录）：
    py -3 app_gui.py
    py -3 app_gui.py --selftest
    py -3 app_gui.py --data data/loop_seed0
    py -3 app_gui.py --data data/semi_viral_eee03

只依赖 numpy、matplotlib；Tkinter 是标准库。不改平台接口。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PLATFORM = ROOT / "platform"
if str(PLATFORM) not in sys.path:
    sys.path.insert(0, str(PLATFORM))

from slam_platform import (  # noqa: E402
    generate_sequence,
    load_associations,
    load_sequence,
    read_tum,
)
from slam_platform.spec import WORLD_SIZE  # noqa: E402


SENSOR_LABEL = {
    "imu": "IMU",
    "wheel_odom": "轮速",
    "lidar_rb": "激光",
    "cam_px": "相机",
}


def lidar_endpoint(pose, z) -> tuple[float, float]:
    r, bearing = float(z[0]), float(z[1])
    th = float(pose[2]) + bearing
    return float(pose[0] + r * np.cos(th)), float(pose[1] + r * np.sin(th))


def index_events(events, associations, times):
    """把事件挂到最接近的真值时刻下标上。"""
    buckets = [[] for _ in range(len(times))]
    for i, (t, sensor, z) in enumerate(events):
        k = int(np.searchsorted(times, t, side="left"))
        if k >= len(times):
            k = len(times) - 1
        if k > 0 and abs(times[k - 1] - t) < abs(times[k] - t):
            k = k - 1
        aid = int(associations[i]) if associations is not None else -2
        buckets[k].append((sensor, z, aid))
    return buckets


def map_bounds(poses, landmarks, est_poses, rectangular):
    """一次计算整段的边界，播放时保持视野不变。"""
    arrays = [poses[:, :2], landmarks[:, :2]]
    if est_poses is not None:
        arrays.append(est_poses[:, :2])
    if rectangular:
        arrays.append([[0, 0], [WORLD_SIZE, WORLD_SIZE]])
    xy = np.vstack(arrays)
    low, high = xy.min(axis=0), xy.max(axis=0)
    pad = 1.0 if rectangular else max(2.0, 0.10 * max(high - low))
    return (low - pad, high + pad)


def load_view(seed: int = 0, noise: bool = True, data_dir: Path | None = None):
    """返回可视化需要的数据字典。"""
    assoc = None
    est_times = est_poses = None
    source = f"generate seed={seed} noise={noise}"
    if data_dir is not None and data_dir.exists():
        seq = load_sequence(data_dir)
        events, gt_poses, gt_map = seq
        times = seq.gt_times
        meta = seq.meta
        assoc_path = data_dir / "associations.npz"
        if assoc_path.exists():
            assoc = load_associations(data_dir)
        est_path = data_dir / "est.tum"
        if est_path.exists():
            est_times, est_poses = read_tum(est_path)
        source = str(data_dir)
    else:
        seq = generate_sequence(seed=seed, noise=noise)
        events, gt_poses, gt_map = seq
        times = seq.gt_times
        meta = seq.meta
        assoc = seq._associations

    if assoc is None:
        assoc = np.full(len(events), -2, dtype=np.int32)
    buckets = index_events(events, assoc, times)
    counts = {name: 0 for name in SENSOR_LABEL}
    for _t, name, _z in events:
        counts[name] = counts.get(name, 0) + 1
    rectangular = meta.get("dataset") == "rounded_rect_2loops"
    return {
        "bounds": map_bounds(gt_poses, gt_map, est_poses, rectangular),
        "rectangular": rectangular,
        "times": times,
        "poses": gt_poses,
        "map": gt_map,
        "buckets": buckets,
        "meta": meta,
        "counts": counts,
        "source": source,
        "est_times": est_times,
        "est_poses": est_poses,
        "n_events": len(events),
    }


def selftest() -> int:
    view = load_view(seed=0, noise=False)
    assert view["poses"].shape[1] == 3
    assert view["map"].shape[0] >= 20
    assert view["counts"]["lidar_rb"] > 0
    assert view["counts"]["cam_px"] > 0
    k = len(view["times"]) // 2
    pose = view["poses"][k]
    n_lidar = sum(1 for s, _, _ in view["buckets"][k] if s == "lidar_rb")
    print(
        f"自检通过：时刻 {view['times'][k]:.2f}s，"
        f"位姿 ({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f})，"
        f"本帧激光 {n_lidar} 条，总事件 {view['n_events']}"
    )
    return 0


def make_app(initial_data: Path | None = None):
    import tkinter as tk
    from tkinter import filedialog, ttk

    import matplotlib

    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyArrowPatch

    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    class App(tk.Tk):
        def __init__(self) -> None:
            super().__init__()
            self.title("SLAM 平台可视化")
            self.geometry("1180x780")
            self.minsize(960, 640)

            self.view = None
            self.k = 0
            self.playing = False
            self._job = None
            self.show_lidar = tk.BooleanVar(value=True)
            self.show_cam = tk.BooleanVar(value=True)
            self.show_est = tk.BooleanVar(value=True)
            self.noise_var = tk.BooleanVar(value=True)
            self.seed_var = tk.IntVar(value=0)

            self._build_controls()
            self._build_figure()
            if initial_data is not None:
                self.reload(data_dir=initial_data)
            else:
                self.reload()

        def _build_controls(self) -> None:
            bar = ttk.Frame(self, padding=(10, 8))
            bar.pack(side=tk.TOP, fill=tk.X)

            ttk.Label(bar, text="种子").pack(side=tk.LEFT)
            ttk.Spinbox(bar, from_=0, to=999, width=5, textvariable=self.seed_var).pack(
                side=tk.LEFT, padx=(2, 8)
            )
            ttk.Checkbutton(bar, text="噪声", variable=self.noise_var).pack(side=tk.LEFT)
            ttk.Button(bar, text="生成并刷新", command=self.reload).pack(side=tk.LEFT, padx=6)
            ttk.Button(bar, text="打开序列目录…", command=self.open_dir).pack(side=tk.LEFT)
            ttk.Checkbutton(
                bar, text="激光", variable=self.show_lidar, command=self.redraw
            ).pack(side=tk.LEFT, padx=(16, 0))
            ttk.Checkbutton(
                bar, text="相机", variable=self.show_cam, command=self.redraw
            ).pack(side=tk.LEFT)
            ttk.Checkbutton(
                bar, text="估计轨迹", variable=self.show_est, command=self.redraw
            ).pack(side=tk.LEFT)

            bar2 = ttk.Frame(self, padding=(10, 0, 10, 6))
            bar2.pack(side=tk.TOP, fill=tk.X)
            ttk.Button(bar2, text="播放", command=self.play).pack(side=tk.LEFT)
            ttk.Button(bar2, text="暂停", command=self.pause).pack(side=tk.LEFT, padx=4)
            ttk.Button(bar2, text="回到起点", command=lambda: self.set_k(0)).pack(
                side=tk.LEFT
            )
            ttk.Label(bar2, text="速度").pack(side=tk.LEFT, padx=(12, 2))
            self.speed_var = tk.IntVar(value=8)
            ttk.Scale(
                bar2,
                from_=1,
                to=40,
                orient=tk.HORIZONTAL,
                length=140,
                variable=self.speed_var,
            ).pack(side=tk.LEFT)

            self.slider = ttk.Scale(
                self, from_=0, to=1, orient=tk.HORIZONTAL, command=self._on_slide
            )
            self.slider.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(0, 4))
            self.status = ttk.Label(self, text="", anchor=tk.W, padding=(10, 2))
            self.status.pack(side=tk.BOTTOM, fill=tk.X)

        def _build_figure(self) -> None:
            frame = ttk.Frame(self)
            frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
            self.fig = Figure(figsize=(11.5, 6.8), dpi=100)
            gs = self.fig.add_gridspec(
                1, 2, width_ratios=[2.2, 1.0], wspace=0.22, left=0.06, right=0.97, top=0.84, bottom=0.08
            )
            self.ax_map = self.fig.add_subplot(gs[0, 0])
            self.ax_cam = self.fig.add_subplot(gs[0, 1])
            self.canvas = FigureCanvasTkAgg(self.fig, master=frame)
            self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
            NavigationToolbar2Tk(self.canvas, frame).update()

        def open_dir(self) -> None:
            path = filedialog.askdirectory(initialdir=str(ROOT / "data"))
            if path:
                self.reload(data_dir=Path(path))

        def reload(self, data_dir: Path | None = None) -> None:
            self.pause()
            self.view = load_view(
                seed=int(self.seed_var.get()),
                noise=bool(self.noise_var.get()),
                data_dir=data_dir,
            )
            n = len(self.view["times"]) - 1
            self.slider.configure(to=max(n, 1))
            self.k = 0
            self.slider.set(0)
            self.redraw()

        def _on_slide(self, value) -> None:
            if self.view is None:
                return
            self.k = int(float(value))
            if not self.playing:
                self.redraw()

        def set_k(self, k: int) -> None:
            if self.view is None:
                return
            self.k = int(np.clip(k, 0, len(self.view["times"]) - 1))
            self.slider.set(self.k)
            self.redraw()

        def play(self) -> None:
            if self.view is None or self.playing:
                return
            self.playing = True
            self._tick()

        def pause(self) -> None:
            self.playing = False
            if self._job is not None:
                self.after_cancel(self._job)
                self._job = None

        def _tick(self) -> None:
            if not self.playing or self.view is None:
                return
            n = len(self.view["times"]) - 1
            if self.k >= n:
                self.playing = False
                return
            step = max(1, int(self.speed_var.get()))
            self.set_k(self.k + step)
            self._job = self.after(30, self._tick)

        def redraw(self) -> None:
            view = self.view
            self.ax_map.clear()
            self.ax_cam.clear()
            if view is None:
                self.canvas.draw_idle()
                return

            times = view["times"]
            poses = view["poses"]
            landmarks = view["map"]
            k = min(self.k, len(times) - 1)
            pose = poses[k]
            t = float(times[k])
            bucket = view["buckets"][k]

            ax = self.ax_map
            if view["rectangular"]:
                ax.plot(
                    [0, WORLD_SIZE, WORLD_SIZE, 0, 0],
                    [0, 0, WORLD_SIZE, WORLD_SIZE, 0],
                    color="0.55",
                    lw=1.2,
                )
            ax.scatter(
                landmarks[:, 0],
                landmarks[:, 1],
                c="#c9a227",
                s=85,
                marker="*",
                zorder=3,
                label=f"路标真值 × {len(landmarks)}",
            )
            for i, (x, y) in enumerate(landmarks):
                ax.annotate(str(i), (x, y), xytext=(4, 4), textcoords="offset points",
                            fontsize=8, color="#744600", zorder=6,
                            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=0.5))

            ax.plot(poses[: k + 1, 0], poses[: k + 1, 1], color="0.2", lw=2.0, label="真值轨迹")
            ax.plot(poses[0, 0], poses[0, 1], "ks", ms=7, label="起点")
            ax.plot(pose[0], pose[1], "o", color="#1f77b4", ms=8, zorder=5)

            arrow = FancyArrowPatch(
                (pose[0], pose[1]),
                (pose[0] + 1.6 * np.cos(pose[2]), pose[1] + 1.6 * np.sin(pose[2])),
                arrowstyle="-|>",
                mutation_scale=14,
                color="#1f77b4",
                lw=1.8,
                zorder=5,
            )
            ax.add_patch(arrow)

            if (
                self.show_est.get()
                and view["est_times"] is not None
                and view["est_poses"] is not None
            ):
                et, ep = view["est_times"], view["est_poses"]
                mask = et <= t + 1e-9
                if np.any(mask):
                    ax.plot(
                        ep[mask, 0],
                        ep[mask, 1],
                        color="#d62728",
                        lw=1.5,
                        label="估计轨迹",
                    )

            lidar_hits = []
            cam_hits = []
            n_clutter = 0
            for sensor, z, aid in bucket:
                if sensor == "lidar_rb" and self.show_lidar.get():
                    ex, ey = lidar_endpoint(pose, z)
                    color = "#d62728" if aid < 0 else "#2ca02c"
                    if aid < 0:
                        n_clutter += 1
                    ax.plot([pose[0], ex], [pose[1], ey], color=color, lw=1.0, alpha=0.85)
                    ax.plot(ex, ey, "o", color=color, ms=4)
                    lidar_hits.append((z, aid))
                elif sensor == "cam_px" and self.show_cam.get() and aid >= 0:
                    lm = landmarks[aid]
                    ax.plot(
                        [pose[0], lm[0]],
                        [pose[1], lm[1]],
                        color="#9467bd",
                        lw=1.0,
                        alpha=0.7,
                        linestyle="--",
                    )
                    cam_hits.append((z, aid))

            low, high = view["bounds"]
            ax.set_xlim(low[0], high[0])
            ax.set_ylim(low[1], high[1])
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.set_title(f"t = {t:.2f} s")
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=4,
                      fontsize=8, columnspacing=1.0, frameon=False)

            cam_ax = self.ax_cam
            meta_cam = view["meta"]["camera"]
            w, h = meta_cam["width"], meta_cam["height"]
            cam_ax.set_xlim(0, w)
            cam_ax.set_ylim(h, 0)
            cam_ax.set_aspect("equal")
            cam_ax.set_xlabel("u (px)")
            cam_ax.set_ylabel("v (px)")
            cam_ax.set_title("当前相机像素")
            cam_ax.grid(alpha=0.25)
            if cam_hits and self.show_cam.get():
                us = [float(z[0]) for z, _ in cam_hits]
                vs = [float(z[1]) for z, _ in cam_hits]
                cam_ax.scatter(us, vs, c="#9467bd", s=40)
                for z, aid in cam_hits:
                    cam_ax.text(float(z[0]) + 4, float(z[1]) - 4, str(aid), fontsize=8)
            else:
                cam_ax.text(
                    0.5,
                    0.5,
                    "本帧无相机观测",
                    transform=cam_ax.transAxes,
                    ha="center",
                    va="center",
                    color="0.5",
                )

            counts = view["counts"]
            self.status.config(
                text=(
                    f"{view['source']} ｜ "
                    f"t={t:6.2f}s  pose=({pose[0]:5.2f},{pose[1]:5.2f},{pose[2]:5.2f}) ｜ "
                    f"本帧激光 {len(lidar_hits)}（杂波 {n_clutter}） "
                    f"相机 {len(cam_hits)} ｜ "
                    f"总计 IMU {counts.get('imu', 0)} / 轮速 {counts.get('wheel_odom', 0)} / "
                    f"激光 {counts.get('lidar_rb', 0)} / 相机 {counts.get('cam_px', 0)}"
                )
            )
            self.canvas.draw_idle()

    return App()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SLAM 平台可视化")
    parser.add_argument("--selftest", action="store_true", help="无界面自检")
    parser.add_argument("--data", type=Path, default=None, help="已生成的序列目录")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    # 无显示环境时不要硬开窗口
    if os.environ.get("SLAM_GUI_SELFTEST") == "1":
        return selftest()
    app = make_app(initial_data=args.data)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
