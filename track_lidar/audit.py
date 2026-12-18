"""A 线的评估侧工具：真值 id 映射、匹配后的地图误差、NEES 序列。

这些函数只给实验脚本与验收脚本用；估计器（EkfSlam）不导入本模块，
所以"估计器不看关联真值"这条约束不被破坏（docs/接口文档 §5）。
"""
from __future__ import annotations

import numpy as np

from .platform_link import nees, wrap_angle

try:  # 平台内部的插值函数，评估口径与平台完全一致
    from slam_platform.metrics import interpolate_poses  # type: ignore
except Exception:  # pragma: no cover
    interpolate_poses = None


def match_ids_to_gt(est_ids, est_xy, gt_map, max_dist: float = 1.0):
    """把估计器内部的地标 id 一对一映射到真值 id（贪心最近邻）。

    返回 dict：内部 id → 真值 id；没匹配上的不存在于表里。
    """
    est_ids = list(est_ids)
    est_xy = np.asarray(est_xy, dtype=float).reshape(-1, 2)
    gt = np.asarray(gt_map, dtype=float).reshape(-1, 2)
    pairs = []
    for k, lid in enumerate(est_ids):
        d = np.linalg.norm(gt - est_xy[k], axis=1)
        for g in range(gt.shape[0]):
            if d[g] <= max_dist:
                pairs.append((float(d[g]), lid, g))
    pairs.sort(key=lambda item: item[0])
    used_gt, used_est, mapping = set(), set(), {}
    for _d, lid, g in pairs:
        if g in used_gt or lid in used_est:
            continue
        used_gt.add(g)
        used_est.add(lid)
        mapping[lid] = g
    return mapping


def remap_ids(est_ids, mapping) -> np.ndarray:
    """把内部的 per-event id 序列换成真值 id 空间（未匹配的记为 -1）。"""
    out = np.full(len(est_ids), -1, dtype=int)
    for i, lid in enumerate(est_ids):
        if lid is not None and int(lid) >= 0:
            out[i] = int(mapping.get(int(lid), -1))
    return out


def map_error_matched(est_ids, est_xy, gt_map, max_dist: float = 1.0):
    """最近邻一对一匹配后，只在匹配对上算地图 RMS。返回 (rmse, n_matched)。"""
    est_ids = list(est_ids)
    est_xy = np.asarray(est_xy, dtype=float).reshape(-1, 2)
    gt = np.asarray(gt_map, dtype=float).reshape(-1, 2)
    pairs = []
    for k, lid in enumerate(est_ids):
        d = np.linalg.norm(gt - est_xy[k], axis=1)
        for g in range(gt.shape[0]):
            if d[g] <= max_dist:
                pairs.append((float(d[g]), k, g))
    pairs.sort(key=lambda item: item[0])
    used_gt, used_est = set(), set()
    errs = []
    for d, k, g in pairs:
        if g in used_gt or k in used_est:
            continue
        used_gt.add(g)
        used_est.add(k)
        errs.append(d)
    if not errs:
        return float("nan"), 0
    return float(np.sqrt(np.mean(np.square(errs)))), len(errs)


def nees_series(times, poses, covs, gt_times, gt_poses):
    """逐时刻的机器人位姿 NEES（状态维数 3）。返回 (times, nees 值)。"""
    times = np.asarray(times, dtype=float).reshape(-1)
    poses = np.asarray(poses, dtype=float)
    covs = np.asarray(covs, dtype=float)
    gt_times = np.asarray(gt_times, dtype=float).reshape(-1)
    gt_poses = np.asarray(gt_poses, dtype=float)
    if interpolate_poses is not None:
        gt_on_est = interpolate_poses(gt_times, gt_poses, times)
    else:  # pragma: no cover
        gt_on_est = np.full((times.shape[0], 3), np.nan)
        idx = np.clip(np.searchsorted(gt_times, times), 0, gt_times.shape[0] - 1)
        gt_on_est[:] = gt_poses[idx]
    vals = []
    keep = []
    for i in range(times.shape[0]):
        if not np.isfinite(gt_on_est[i, 0]):
            continue
        try:
            vals.append(float(nees(poses[i], covs[i], gt_on_est[i], angle_idx=(2,))))
            keep.append(times[i])
        except (ValueError, np.linalg.LinAlgError):
            continue
    return np.asarray(keep, dtype=float), np.asarray(vals, dtype=float)


def coverage_interval(dof: int = 3, level: float = 0.95):
    """NEES 的双侧覆盖区间（卡方分位，表值，避免依赖 scipy）。"""
    table = {
        (3, 0.95): (0.21580, 9.34840),
        (3, 0.99): (0.11483, 11.34487),
    }
    return table.get((dof, level), (float("nan"), float("nan")))
