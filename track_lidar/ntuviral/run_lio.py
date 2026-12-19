"""A 线在 NTU VIRAL eee_03 上的激光里程计（E7 公开数据对照的实验入口）。

口径：
- 前端是「体素平面地图 + 点面 ICP」的连续配准，不涉及路标、不涉及数据关联；
- 输出机体轨迹（FLU：x 前 y 左 z 上）；
- 评估按官方公式把机体轨迹转到 Leica 棱镜上（p_prism = p_body + R_body_to_world·t_body_prism），
  与 gt.tum 按 0.1 s 最近邻关联，允许刚体对齐（Umeyama，不带尺度），
  报对齐前后的 3D 位置 ATE 与位移 RPE（Δt=1 s）；
- 官方 README 的参考线 ATE ≤ 0.20 m / RPE ≤ 0.03 m 只作参照：本机是 CPU、点云未去斜。

用法（仓库根，先 export OPENBLAS_NUM_THREADS=1 PYTHONIOENCODING=utf-8）：
    py -3 -B -m track_lidar.ntuviral.run_lio --progress 200
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from . import dataset, icp
from .se3 import se3_direct, transform_points, umeyama_rigid, write_tum

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "ntu_viral" / "eee_03"
CSV_HEADER = ["日期", "实验名", "数据集", "种子", "ATE_m", "RPE_m", "地图误差_m", "耗时_s", "备注"]


def associate(est_times: np.ndarray, gt_times: np.ndarray, max_dt: float) -> tuple[np.ndarray, np.ndarray]:
    """每个估计时刻找最近的 GT 时刻，超过 max_dt 的丢掉。返回 (est 行号, gt 行号)。"""
    est_times = np.asarray(est_times, dtype=float).reshape(-1)
    gt_times = np.asarray(gt_times, dtype=float).reshape(-1)
    pos = np.searchsorted(gt_times, est_times)
    pos_c = np.clip(pos, 0, gt_times.size - 1)
    cands = np.stack([np.clip(pos - 1, 0, gt_times.size - 1), pos_c], axis=1)
    d = np.abs(gt_times[cands] - est_times[:, None])
    pick = np.argmin(d, axis=1)
    best_gt = cands[np.arange(est_times.size), pick]
    best_dt = d[np.arange(est_times.size), pick]
    keep = np.flatnonzero(best_dt <= max_dt)
    return keep, best_gt[keep]


def translational_rpe(est_xyz: np.ndarray, gt_xyz: np.ndarray, times: np.ndarray,
                      delta: float) -> float:
    """位移 RPE：对每对间隔 Δt≈delta 的行，比较相对位移（两边都已对齐、只比位置）。"""
    est_xyz = np.asarray(est_xyz, dtype=float)
    gt_xyz = np.asarray(gt_xyz, dtype=float)
    times = np.asarray(times, dtype=float).reshape(-1)
    if times.size < 2:
        return float("nan")
    errors = []
    for i in range(times.size):
        j = int(np.searchsorted(times, times[i] + delta, side="left"))
        if j <= i or j >= times.size:
            continue
        if times[j] - times[i] <= 0:
            continue
        errors.append(np.linalg.norm((est_xyz[j] - est_xyz[i]) - (gt_xyz[j] - gt_xyz[i])))
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")


def error_stats(diff_xyz: np.ndarray) -> dict:
    n = np.linalg.norm(np.asarray(diff_xyz, dtype=float), axis=1)
    return {"ate_rmse": float(np.sqrt(np.mean(n ** 2))), "mean": float(np.mean(n)),
            "median": float(np.median(n)), "std": float(np.std(n)), "max": float(np.max(n)),
            "final": float(n[-1]) if n.size else float("nan")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="NTU VIRAL eee_03 激光里程计（E7）")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--kind", default="horz", choices=("horz", "vert"), help="用哪个激光（水平/垂直）")
    p.add_argument("--out", default=str(ROOT / "track_lidar" / "ntuviral" / "est_e7.tum"))
    p.add_argument("--dump", default=str(ROOT / "track_lidar" / "ntuviral" / "dump_e7.npz"))
    p.add_argument("--summary", default=str(ROOT / "track_lidar" / "ntuviral" / "summary_e7.json"))
    p.add_argument("--csv", default=str(ROOT / "track_lidar" / "ntuviral" / "experiments_e7.csv"))
    p.add_argument("--name", default="E7-lio")
    p.add_argument("--max-frames", type=int, default=0, help="只跑前若干帧（0 = 全跑）")
    p.add_argument("--pre-roll", type=float, default=0.0, help="真值起点之前多跑几秒，便于地图预热")
    p.add_argument("--max-range", type=float, default=45.0)
    p.add_argument("--scan-voxel", type=float, default=0.2)
    # 16 线激光稀疏：0.8 m 体素里几乎凑不出竖直平面（实测 28 个平面中只有 4 个），
    # 只有地面约束则水平方向不可观，ICP 会停在原地。1.6 m / 8 点是实测最好的一组。
    p.add_argument("--map-voxel", type=float, default=1.6)
    p.add_argument("--map-min-points", type=int, default=8)
    p.add_argument("--planarity", type=float, default=0.1)
    p.add_argument("--lambda-min-max", type=float, default=0.01)
    p.add_argument("--sheet-ratio", type=float, default=0.05,
                   help="次小/最大特征值之比下限，用来剔掉线状退化体素")
    p.add_argument("--max-iter", type=int, default=12)
    p.add_argument("--max-res", type=float, default=1.0)
    p.add_argument("--huber", type=float, default=0.4)
    p.add_argument("--keyframe-dist", type=float, default=0.4)
    p.add_argument("--map-window", type=int, default=0,
                   help="滑窗地图只保留最近 N 帧（0 = 全局地图，误差会随拼图累积）")
    p.add_argument("--assoc", type=float, default=0.1)
    p.add_argument("--dt-rpe", type=float, default=1.0)
    p.add_argument("--progress", type=int, default=200)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    data_dir = Path(args.data)
    if not data_dir.is_dir():
        print(f"[FAIL] 数据目录不存在：{data_dir}")
        return 2
    meta = dataset.load_meta(data_dir)
    gt_times, gt_poses = dataset.load_gt(data_dir)
    t_body_prism = dataset.t_body_prism(data_dir)
    t_gt0, t_gt1 = float(gt_times[0]), float(gt_times[-1])

    recs = dataset.lidar_records(data_dir, args.kind)
    t_lo = t_gt0 - float(args.pre_roll)
    frames = [r for r in recs if t_lo <= r[1] <= t_gt1]
    if args.max_frames:
        frames = frames[: int(args.max_frames)]
    if not frames:
        print("[FAIL] 真值区间内没有激光帧，检查 --kind 与数据")
        return 2
    if not args.quiet:
        dur = meta.get("bag_duration_s")
        dur_s = f"{float(dur):.1f} s" if dur else "未记录"
        print(f"数据 {data_dir}")
        print(f"序列时长 {dur_s}，真值覆盖 {t_gt1 - t_gt0:.1f} s "
              f"（{t_gt0:.3f}–{t_gt1:.3f}），本次跑 {len(frames)} 帧"
              + (f"（含真值前 {args.pre_roll:.1f} s 预热）" if args.pre_roll else ""))

    pmap = icp.PlaneMap(size=args.map_voxel, min_points=args.map_min_points,
                        planarity=args.planarity, lambda_min_max=args.lambda_min_max,
                        sheet_ratio=args.sheet_ratio)
    times, poses = [], []
    pairs_hist, res_hist, iter_hist = [], [], []
    T_prev2 = T_prev = None
    last_map_add = None
    hist = deque(maxlen=int(args.map_window)) if args.map_window > 0 else None
    t_start = time.perf_counter()
    for k, (idx, t, start, count) in enumerate(frames):
        pts = dataset.read_lidar_frame(data_dir, args.kind, int(start), int(count))
        if args.max_range > 0 and pts.shape[0]:
            keep = np.linalg.norm(pts, axis=1) <= args.max_range
            pts = pts[keep]
        pts_ds = icp.downsample(pts, args.scan_voxel)
        if T_prev is None:
            T_init = np.eye(4)                  # 第一帧：地图还是空的，位姿就取在原点
        elif T_prev2 is None:
            T_init = T_prev.copy()              # 第二帧：还没有速度先验，先原地起步
        else:
            rel = np.linalg.inv(T_prev2) @ T_prev
            T_init = T_prev @ rel               # 恒定速度外推
        if hist is not None:
            # 滑窗地图：每帧只用最近 N 帧重新建图，历次误差不会随拼图累积进地图
            pmap = icp.PlaneMap(size=args.map_voxel, min_points=args.map_min_points,
                                planarity=args.planarity, lambda_min_max=args.lambda_min_max,
                                sheet_ratio=args.sheet_ratio)
            for T_h, p_h in hist:
                pmap.add(transform_points(T_h, p_h))
        T, info = icp.icp_scan_to_map(pmap, pts_ds, T_init, max_iter=args.max_iter,
                                      max_res=args.max_res, huber=args.huber)
        times.append(float(t))
        poses.append(T.copy())
        pairs_hist.append(info["pairs"])
        res_hist.append(info["res_mean"])
        iter_hist.append(info["iters"])
        if hist is not None:
            hist.append((T.copy(), pts_ds))
        else:
            moved = last_map_add is None or float(np.linalg.norm(T[:3, 3] - last_map_add)) >= args.keyframe_dist
            if moved:
                pmap.add(transform_points(T, pts_ds))
                last_map_add = T[:3, 3].copy()
        T_prev2, T_prev = T_prev, T
        if args.progress and not args.quiet and (k + 1) % args.progress == 0:
            el = time.perf_counter() - t_start
            print(f"  {k + 1}/{len(frames)} 帧  t={t - t_gt0:7.1f} s  "
                  f"位置 {T[0, 3]:7.2f} {T[1, 3]:7.2f} {T[2, 3]:6.2f}  "
                  f"内点 {info['pairs']:5d}  残差 {info['res_mean']:.3f} m  "
                  f"体素 {pmap.stats()['planar']}/{pmap.stats()['voxels']}  已用 {el:.0f} s")
    elapsed = time.perf_counter() - t_start

    est_times = np.asarray(times, dtype=float)
    est_T = np.asarray(poses, dtype=float)
    write_tum(args.out, est_times, est_T)

    # ---- 机体 → 棱镜 ----
    p_body = est_T[:, :3, 3]
    R_wb = est_T[:, :3, :3]
    p_prism = p_body + np.einsum("nij,j->ni", R_wb, t_body_prism)
    keep, gt_idx = associate(est_times, gt_times, args.assoc)
    p_gt = gt_poses[gt_idx, :3, 3]
    if keep.size < 3:
        print(f"[FAIL] 关联上的只有 {keep.size} 帧，无法评估")
        return 2
    full_rows = float(est_times.size)
    before = error_stats(p_prism[keep] - p_gt)
    R_al, t_al = umeyama_rigid(p_prism[keep], p_gt)
    p_al = p_prism[keep] @ R_al.T + t_al
    after = error_stats(p_al - p_gt)
    rpe = translational_rpe(p_al, p_gt, est_times[keep], args.dt_rpe)
    # 分四段看误差是否随时间增长（优度不只在一个数上）
    quarters = []
    n_q = keep.size
    for q in range(4):
        lo, hi = (q * n_q) // 4, ((q + 1) * n_q) // 4
        if hi - lo < 2:
            quarters.append(None)
            continue
        quarters.append(error_stats(p_al[lo:hi] - p_gt[lo:hi])["ate_rmse"])
    align_trans = float(np.linalg.norm(t_al))
    align_rot = float(np.degrees(np.arccos(np.clip((np.trace(R_al) - 1.0) / 2.0, -1.0, 1.0))))

    result = {
        "name": args.name,
        "dataset": f"ntu_viral/{data_dir.name}",
        "kind": args.kind,
        "frames_total": int(full_rows),
        "frames_associated": int(keep.size),
        "duration_s": float(est_times[-1] - est_times[0]),
        "elapsed_s": float(elapsed),
        "ate_before_m": before["ate_rmse"],
        "ate_after_m": after["ate_rmse"],
        "rpe_m": rpe,
        "rpe_dt_s": float(args.dt_rpe),
        "stats_before": before,
        "stats_after": after,
        "quarters_ate_after": quarters,
        "align": {"translation_m": align_trans, "rotation_deg": align_rot},
        "icp": {"pairs_mean": float(np.mean(pairs_hist)), "pairs_min": int(np.min(pairs_hist)),
                "res_mean": float(np.nanmean(res_hist)), "res_p95": float(np.nanpercentile(res_hist, 95)),
                "iter_mean": float(np.mean(iter_hist)),
                "frame_times_p95": float(np.percentile(np.diff(est_times), 95))},
        "map": pmap.stats(),
        "prism_offset_flu_m": t_body_prism.tolist(),
        "params": {k: getattr(args, k) for k in ("kind", "max_range", "scan_voxel", "map_voxel",
                                                 "map_min_points", "planarity", "lambda_min_max",
                                                 "max_iter", "max_res", "huber", "keyframe_dist",
                                                 "map_window")},
    }
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    # 地图只导出体素均值（够画图，文件也小）
    np.savez_compressed(
        args.dump, times=est_times, poses=est_T, pairs=np.asarray(pairs_hist, dtype=float),
        res=np.asarray(res_hist, dtype=float), iters=np.asarray(iter_hist, dtype=float),
        map_mean=pmap.mean, map_valid=pmap.valid, gt_times=gt_times, gt_poses=gt_poses,
        t_body_prism=t_body_prism, name=np.asarray(args.name), kind=np.asarray(args.kind),
    )

    if not args.quiet:
        print()
        print(f"真值区间 {t_gt1 - t_gt0:.1f} s，"
              f"估计 {float(est_times[-1] - est_times[0]):.1f} s，关联 {keep.size}/{full_rows} 帧")
        print(f"ICP：内点中位 {np.median(pairs_hist):.0f}，点面残差均值 {np.nanmean(res_hist):.3f} m，"
              f"平均迭代 {np.mean(iter_hist):.2f} 次，地图 {pmap.stats()}")
        print(f"对齐前 ATE {before['ate_rmse']:.3f} m；对齐后 {after['ate_rmse']:.3f} m"
              f"（均值 {after['mean']:.3f}、中位 {after['median']:.3f}、最大 {after['max']:.3f}）")
        print(f"对齐 R {align_rot:.2f}° t {align_trans:.3f} m；RPE(Δt={args.dt_rpe:g}s) {rpe:.4f} m")
        print(f"分段 ATE（对齐后，按关联帧四等分）："
              + " / ".join("—" if v is None else f"{v:.3f}" for v in quarters))
        ok_ate = after["ate_rmse"] <= 0.20
        ok_rpe = rpe <= 0.03
        print(f"官方参考线 ATE ≤ 0.20 m：{'达标' if ok_ate else '未达标'}；"
              f"RPE ≤ 0.03 m：{'达标' if ok_rpe else '未达标'}")
        print(f"总耗时 {elapsed:.1f} s（{elapsed / max(1, len(frames)) * 1000:.0f} ms/帧）")
        print(f"写出 {args.out}、{args.dump}、{args.summary}")

    if args.csv:
        note = (f"kind={args.kind}; 体素平面 ICP; map_voxel={args.map_voxel}; scan_voxel={args.scan_voxel}; "
                f"地图基座={'滑窗' + str(args.map_window) + '帧' if args.map_window else '全局'}; "
                f"关联 {keep.size}/{full_rows}; 对齐后 ATE={after['ate_rmse']:.4f}; "
                f"对齐 t={align_trans:.3f} m R={align_rot:.2f}°; 内点中位 {np.median(pairs_hist):.0f}; "
                f"残差均值 {np.nanmean(res_hist):.3f} m; 地图 {pmap.stats()['planar']} 平面体素")
        row = ["2026-12-19", args.name, result["dataset"], "0",
               f"{after['ate_rmse']:.6g}", f"{rpe:.6g}", "nan", f"{elapsed:.4f}", note]
        path = Path(args.csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.is_file()
        with path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            if write_header:
                w.writerow(CSV_HEADER)
            w.writerow(row)
    return 0 if (after["ate_rmse"] <= 0.20 and rpe <= 0.03) else 1


if __name__ == "__main__":
    raise SystemExit(main())
