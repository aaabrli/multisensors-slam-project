"""A 线的独立 ATE/RPE 复核（docs/02 §6 的 “ATE/RPE vs evo” 一行）。

本机没有 evo，所以这里用一份不依赖平台 metrics 的独立 NumPy 实现重算 ATE 与 RPE，
再与平台的 `evaluate_poses` 对照；两者口径若有任何偏差都会在这里暴露。

用法（仓库根目录）：
  py -3 -B tools/verify/check_a_metrics.py
  py -3 -B tools/verify/check_a_metrics.py --est track_lidar/est_graph_jcbb.tum
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "platform"))

from slam_platform import evaluate_poses, load_sequence, read_tum, wrap_angle  # noqa: E402


def interp_pose(times, poses, t):
    """独立实现：位置线性插值、航向最短弧插值；超范围返回 None。"""
    times = np.asarray(times, dtype=float)
    poses = np.asarray(poses, dtype=float)
    if t < times[0] - 1e-12 or t > times[-1] + 1e-12:
        return None
    j = int(np.searchsorted(times, t))
    if j == 0:
        return poses[0].copy()
    if j >= times.shape[0]:
        return poses[-1].copy()
    t0, t1 = times[j - 1], times[j]
    w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
    p = poses[j - 1] * (1.0 - w) + poses[j] * w
    dth = wrap_angle(poses[j, 2] - poses[j - 1, 2])
    p[2] = wrap_angle(poses[j - 1, 2] + w * dth)
    return p


def body_delta(pi, pj):
    """机体位移：把世界位移旋到 i 时刻的机体系。"""
    th = float(pi[2])
    c, s = np.cos(th), np.sin(th)
    d = np.asarray(pj[:2], dtype=float) - np.asarray(pi[:2], dtype=float)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def ate_rpe_independent(est_times, est_poses, gt_times, gt_poses, delta=1.0, tol=0.05):
    est_times = np.asarray(est_times, dtype=float)
    est_poses = np.asarray(est_poses, dtype=float)
    gt_times = np.asarray(gt_times, dtype=float)
    gt_poses = np.asarray(gt_poses, dtype=float)

    gt_on_est = np.full((est_times.shape[0], 3), np.nan)
    for i, t in enumerate(est_times):
        p = interp_pose(gt_times, gt_poses, float(t))
        if p is not None:
            gt_on_est[i] = p
    keep = np.isfinite(gt_on_est[:, 0])
    if not keep.any():
        return float("nan"), float("nan"), 0, 0
    pos_err = np.linalg.norm(est_poses[keep, :2] - gt_on_est[keep, :2], axis=1)
    ate = float(np.sqrt(np.mean(np.square(pos_err))))

    idx = np.searchsorted(est_times, est_times + delta)
    rpes = []
    for i in range(est_times.shape[0]):
        if not keep[i]:
            continue
        target = est_times[i] + delta
        cand = []
        for j in (idx[i] - 1, idx[i], idx[i] + 1):
            if 0 <= j < est_times.shape[0] and keep[j]:
                cand.append((abs(est_times[j] - target), j))
        if not cand:
            continue
        dt_min, j = min(cand)
        if dt_min > tol:
            continue
        rpes.append(np.linalg.norm(body_delta(est_poses[i], est_poses[j])
                                   - body_delta(gt_on_est[i], gt_on_est[j])))
    rpe = float(np.sqrt(np.mean(np.square(rpes)))) if rpes else float("nan")
    return ate, rpe, int(keep.sum()), len(rpes)


def synthetic_case(seed=7):
    """用真值加确定性扰动造一条估计轨迹：估计时刻比真值稀，专门检验插值口径。"""
    seq = load_sequence(ROOT / "data" / "loop_seed0")
    gt_times = np.asarray(seq.gt_times, dtype=float)
    gt_poses = np.asarray(seq.gt_poses, dtype=float)
    rng = np.random.default_rng(seed)
    est_times = np.arange(0.0, gt_times[-1] + 1e-9, 0.1)
    est_poses = np.array([interp_pose(gt_times, gt_poses, float(t)) for t in est_times])
    est_poses[:, :2] += rng.normal(0.0, 0.05, size=(est_times.shape[0], 2))
    est_poses[:, 2] = np.array([wrap_angle(v + rng.normal(0.0, 0.002))
                                for v in est_poses[:, 2]])
    return est_times, est_poses, gt_times, gt_poses


def main(argv=None):
    p = argparse.ArgumentParser(description="独立复核 ATE/RPE 口径")
    p.add_argument("--est", default=None, help="可选：一条 est.tum，额外复核真实结果")
    args = p.parse_args(argv)

    cases = [("合成扰动轨迹", synthetic_case())]
    if args.est:
        seq = load_sequence(ROOT / "data" / "loop_seed0")
        est_times, est_poses = read_tum(args.est)
        cases.append((args.est, (np.asarray(est_times, dtype=float),
                                 np.asarray(est_poses, dtype=float),
                                 np.asarray(seq.gt_times, dtype=float),
                                 np.asarray(seq.gt_poses, dtype=float))))

    fails = 0
    for label, (est_times, est_poses, gt_times, gt_poses) in cases:
        ate_p, rpe_p, _ = evaluate_poses(est_times, est_poses, gt_times, gt_poses)
        ate_i, rpe_i, n_pos, n_rpe = ate_rpe_independent(est_times, est_poses,
                                                         gt_times, gt_poses)
        d_ate, d_rpe = abs(ate_p - ate_i), abs(rpe_p - rpe_i)
        ok = d_ate < 1e-9 and d_rpe < 1e-9
        fails += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: "
              f"ATE 平台={ate_p:.9f} 独立={ate_i:.9f} |差|={d_ate:.3e}；"
              f"RPE 平台={rpe_p:.9f} 独立={rpe_i:.9f} |差|={d_rpe:.3e}"
              f"（用于 ATE 的时刻 {n_pos}，用于 RPE 的间隔 {n_rpe}）")
    print("注：平台与独立实现的 ATE 都是世界系位置 RMS，不做轨迹对齐；"
          "RPE 是 1 s 间隔的机体位移差 RMS，时间容差 0.05 s。")
    return 1 if fails else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
