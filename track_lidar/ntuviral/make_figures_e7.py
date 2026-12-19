"""E7 公开对照（NTU VIRAL `eee_03`）的图：轨迹对照与误差随时间。

用法（仓库根目录）：
  py -3 -B -m track_lidar.ntuviral.make_figures_e7

产出 `report/figures/e7_trajectories.png`、`report/figures/e7_position_errors.png`，
并把评估数字打印出来（口径与 `run_lio` 完全一致：杆臂用估计姿态旋转后比、允许刚体对齐）。
本模块只做评估侧的事，估计器不导入它。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import dataset  # noqa: E402
from .run_lio import associate, error_stats, parse_args, translational_rpe, umeyama_rigid  # noqa: E402

EST = Path("track_lidar/ntuviral/est_e7.tum")


def load(est_path: Path, data_dir: Path, assoc: float) -> dict:
    t_est, T_est = dataset.read_tum(est_path)
    t_gt, T_gt = dataset.load_gt(data_dir)
    t_prism = dataset.t_body_prism(data_dir)
    p_prism = T_est[:, :3, 3] + np.einsum("nij,j->ni", T_est[:, :3, :3], t_prism)
    keep, gt_idx = associate(t_est, t_gt, assoc)
    p_gt = T_gt[gt_idx, :3, 3]
    R_al, t_al = umeyama_rigid(p_prism[keep], p_gt)
    p_al = p_prism[keep] @ R_al.T + t_al
    rot = float(np.degrees(np.arccos(np.clip((np.trace(R_al) - 1.0) / 2.0, -1.0, 1.0))))
    return {
        "t": t_est[keep], "est": p_al, "gt": p_gt,
        "ate_before": error_stats(p_prism[keep] - p_gt),
        "ate_after": error_stats(p_al - p_gt),
        "align_rot_deg": rot, "align_trans_m": float(np.linalg.norm(t_al)),
        "frames": int(keep.size), "frames_total": int(t_est.size),
        "t_prism": t_prism,
    }


def fig_trajectories(d: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
    ax = axes[0]
    ax.plot(d["gt"][:, 0], d["gt"][:, 1], "k-", lw=1.6, label="真值（Leica 棱镜）")
    ax.plot(d["est"][:, 0], d["est"][:, 1], color="#1f77b4", lw=1.2, label="A 线 体素平面 ICP")
    ax.plot(d["gt"][0, 0], d["gt"][0, 1], "ko", ms=5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("水平投影（对齐后）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    ax = axes[1]
    t0 = d["t"][0]
    ax.plot(d["t"] - t0, d["gt"][:, 2], "k-", lw=1.6, label="真值")
    ax.plot(d["t"] - t0, d["est"][:, 2], color="#1f77b4", lw=1.2, label="A 线")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("z [m]")
    ax.set_title("高度（序列有 4.75 m 爬升，是三维场景）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.suptitle("A 线：NTU VIRAL eee_03 轨迹对照（1507 帧，150.8 s，路径 127.8 m）")
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def fig_errors(d: dict, rpe: float, dt_rpe: float, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    err = np.linalg.norm(d["est"] - d["gt"], axis=1)
    ax = axes[0]
    ax.plot(d["t"] - d["t"][0], err, color="#d62728", lw=1.0)
    ax.set_xlabel("t [s]")
    ax.set_ylabel("位置误差 [m]")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_title(f"对齐后位置误差（RMS {d['ate_after']['ate_rmse']:.3f} m，"
                 f"最大 {d['ate_after']['max']:.3f} m）")
    ax.grid(alpha=0.3)

    ax = axes[1]
    le = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d["est"], axis=0), axis=1))])
    lg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(d["gt"], axis=0), axis=1))])
    ax.plot(d["t"] - d["t"][0], lg, "k-", lw=1.6, label=f"真值 {lg[-1]:.1f} m")
    ax.plot(d["t"] - d["t"][0], le, color="#1f77b4", lw=1.2, label=f"A 线 {le[-1]:.1f} m")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("累计路径长度 [m]")
    ax.set_title(f"里程超长 {le[-1] / lg[-1]:.3f}×（未去畸变、无回环）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.suptitle(f"A 线：NTU VIRAL eee_03 误差（1 s RPE {rpe:.4f} m）")
    fig.tight_layout()
    fig.savefig(out_path, dpi=144)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E7 公开对照的图")
    ap.add_argument("--est", default=str(EST))
    ap.add_argument("--data", default="data/ntu_viral/eee_03")
    ap.add_argument("--figures", default="report/figures")
    args = ap.parse_args(argv)
    base = parse_args([])  # 口径与 run_lio 的默认值保持同一份代码
    d = load(Path(args.est), Path(args.data), base.assoc)
    rpe = translational_rpe(d["est"], d["gt"], d["t"], base.dt_rpe)
    fdir = Path(args.figures)
    fdir.mkdir(parents=True, exist_ok=True)
    fig_trajectories(d, fdir / "e7_trajectories.png")
    fig_errors(d, rpe, base.dt_rpe, fdir / "e7_position_errors.png")
    print(f"关联 {d['frames']}/{d['frames_total']} 帧；对齐 R {d['align_rot_deg']:.2f}° "
          f"t {d['align_trans_m']:.3f} m")
    print(f"对齐前 ATE {d['ate_before']['ate_rmse']:.3f} m；对齐后 "
          f"{d['ate_after']['ate_rmse']:.3f} m（均值 {d['ate_after']['mean']:.3f}、"
          f"中位 {d['ate_after']['median']:.3f}、最大 {d['ate_after']['max']:.3f}）")
    print(f"RPE(Δt={base.dt_rpe:g}s) {rpe:.4f} m；杆臂 {np.round(d['t_prism'], 6).tolist()}")
    print(f"写出 {fdir / 'e7_trajectories.png'}、{fdir / 'e7_position_errors.png'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
