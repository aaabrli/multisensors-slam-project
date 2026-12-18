"""诊断：无噪声序列上 EKF 出现「一个真值路标被建成多个」与姿态抖动。

用法（从仓库根执行）：
    py -3 -B -m track_lidar.experiments.diagnose_ideal --seconds 60

按事件时间序跑与 run_slam 相同的循环，用平台关联真值（associations.npz，
只在评估侧读，估计器不读）逐事件比对：
- 每个真值路标被哪些估计器 id 认领过（重复建标）；
- 第一次「错误关联」：判成 matched/pending 的估计器 id 的位置离该次量测的
  真值路标超过阈值；
- 位姿误差时间线与最大误差。
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .. import platform_link  # noqa: F401  (先插 platform 到 sys.path)
from slam_platform.metrics import interpolate_poses

from ..associator import Measurement
from ..config import LidarSlamConfig
from ..ekf_slam import EkfSlam
from ..run_slam import load_data
from ..platform_link import load_associations


def pose_error(t: float, pose, gt_times, gt_poses) -> float:
    """估计位姿与真值的平面位置误差（真值按时刻插值）。"""
    gt = interpolate_poses(np.asarray(gt_times, dtype=float),
                           np.asarray(gt_poses, dtype=float),
                           np.array([t], dtype=float))[0]
    return float(np.hypot(gt[0] - pose[0], gt[1] - pose[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/loop_seed0_ideal")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--method", default="nn", choices=("nn", "jcbb"))
    ap.add_argument("--dist", type=float, default=1.0, help="判错误关联的位置阈值 m")
    ap.add_argument("--timeline", type=float, nargs="*", default=(5.0, 10.0, 15.0, 20.0,
                                                                 25.0, 30.0, 40.0, 50.0, 60.0))
    ap.add_argument("--window", type=float, nargs=2, default=None,
                    metavar=("T0", "T1"), help="在该时间窗内逐帧打印细节")
    args = ap.parse_args(argv)

    seq = load_data(args.data, seed=0, sensors=("wheel_odom", "lidar_rb"), noise=False)
    events = list(seq.events)
    gt_times = np.asarray(seq.gt_times, dtype=float)
    gt_poses = np.asarray(seq.gt_poses, dtype=float)
    gt_map = np.asarray(seq.gt_map, dtype=float)
    assoc = np.asarray(load_associations(args.data), dtype=int)

    keep = [k for k, e in enumerate(events) if float(e[0]) <= args.seconds]
    events = [events[k] for k in keep]
    assoc = assoc[keep]

    cfg = LidarSlamConfig(method=args.method)
    ekf = EkfSlam(cfg, init_pose=gt_poses[0].copy())

    claimed: dict[int, list] = {}
    when: dict[int, float] = {}
    bad_assoc: list = []
    new_after_claim: list = []
    errs: list = []
    decisions: dict[str, int] = {}

    i, n = 0, len(events)
    while i < n:
        t = float(events[i][0])
        j = i
        while j < n and float(events[j][0]) == t:
            j += 1

        for k in range(i, j):
            if events[k][1] == "wheel_odom":
                ekf.predict(float(events[k][2][0]), float(events[k][2][1]))

        lidx = [k for k in range(i, j) if events[k][1] == "lidar_rb"]
        if lidx:
            pose_prior = ekf.pose.copy()
            scan = [Measurement(z=np.asarray(events[k][2], dtype=float)[:2],
                                sensor_id="lidar_rb", time=t, index=k) for k in lidx]
            recs = ekf.process_scan(scan, t)
            for k, rec in zip(lidx, recs):
                decisions[rec.decision] = decisions.get(rec.decision, 0) + 1
                g = int(assoc[k])
                if g < 0 or rec.landmark_id is None or rec.landmark_id < 0:
                    continue
                lid = int(rec.landmark_id)
                if rec.decision in ("matched", "pending"):
                    if lid not in claimed.setdefault(g, []):
                        if claimed[g] and rec.decision == "new":
                            pass
                        claimed[g].append(lid)
                        when.setdefault(g, t)
                    d = float(np.linalg.norm(np.asarray(ekf.landmark(lid))[:2] - gt_map[g]))
                    if d > args.dist:
                        bad_assoc.append((t, g, lid, d, ekf.pose.copy(), rec.d2))
                if rec.decision == "new":
                    if claimed.get(g):
                        new_after_claim.append((t, g, lid, list(claimed[g]),
                                                ekf.pose.copy()))
                    claimed.setdefault(g, [])
            if args.window is not None and args.window[0] <= t <= args.window[1]:
                err_before = pose_error(t, pose_prior, gt_times, gt_poses)
                err_after = pose_error(t, ekf.pose, gt_times, gt_poses)
                jump = float(np.hypot(ekf.pose[0] - pose_prior[0],
                                      ekf.pose[1] - pose_prior[1]))
                print(f"  t={t:.2f} 误差 {err_before:.3f}->{err_after:.3f} "
                      f"更新位移 {jump:.3f} m 地标 {ekf.landmark_count()} "
                      f"待确认 {len(ekf.pending)}")
                p_min = float(np.linalg.eigvalsh(0.5 * (ekf.P + ekf.P.T)).min())
                blk_min = float("inf")
                for lid in ekf.landmark_ids():
                    s0, e0 = ekf.landmark_slice(lid)
                    blk = ekf.P[s0:e0, s0:e0]
                    blk_min = min(blk_min, float(np.linalg.eigvalsh(0.5 * (blk + blk.T)).min()))
                print(f"      min_eig(P)={p_min:.3e} min_eig(地标块)={blk_min:.3e}")
                if jump > 0.05:
                    for k, rec in zip(lidx, recs):
                        g = int(assoc[k])
                        print(f"      gt {g:>3} {rec.decision:<8} id {rec.landmark_id:>3} "
                              f"d2 {rec.d2:8.2f}")

        errs.append((t, pose_error(t, ekf.pose, gt_times, gt_poses),
                     ekf.pose.copy(), ekf.landmark_count(), len(ekf.pending)))
        i = j

    print(f"data={args.data} seconds={args.seconds:g} method={args.method}")
    print(f"决策计数 {decisions}")
    print(f"估计器地标 {ekf.landmark_count()}，待确认 {len(ekf.pending)}，"
          f"真值地标 {gt_map.shape[0]}")
    multi = {g: v for g, v in claimed.items() if len(v) > 1}
    print(f"被多个估计器 id 认领的真值路标 {len(multi)} 个（前 8）：")
    for g, lids in sorted(multi.items())[:8]:
        print(f"  gt {g}: 估计器 id {lids} 首次 t={when.get(g, -1):.2f}")
    print(f"已被认领又判成 new 的次数 {len(new_after_claim)}（前 5）：")
    for t, g, lid, prev, pose in new_after_claim[:5]:
        e = pose_error(t, pose, gt_times, gt_poses)
        print(f"  t={t:.2f} gt {g} 已认领 {prev} 位姿误差 {e:.3f}")
    print(f"错误关联（估计器地标离该量测真值 > {args.dist:g} m）{len(bad_assoc)} 次（前 5）：")
    for t, g, lid, d, pose, d2 in bad_assoc[:5]:
        e = pose_error(t, pose, gt_times, gt_poses)
        print(f"  t={t:.2f} gt {g} 关联到 id {lid} 距离 {d:.3f} m d2={d2:.2f} 位姿误差 {e:.3f}")
    if errs:
        worst = max(errs, key=lambda r: r[1])
        print(f"位姿误差最大 {worst[1]:.3f} m 在 t={worst[0]:.2f} "
              f"pose={np.round(worst[2], 3).tolist()}")
        for step in args.timeline:
            near = [r for r in errs if r[0] <= step]
            if near:
                print(f"  t<= {step:g}s 误差 {near[-1][1]:.3f} m 地标 {near[-1][3]} "
                      f"待确认 {near[-1][4]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
