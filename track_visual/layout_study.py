"""在双圈与 E8 上分别改变空间布局。每个布局始终使用同一组坐标。"""
import argparse
from itertools import groupby
from pathlib import Path

import numpy as np

from .landmark_study import PROJECT, prepare, evaluate_layout, projections, write_csv
from slam_platform import load_sequence, load_associations, evaluate_poses

DATASETS = {"loop": "loop_seed0", "e8": "semi_viral_eee03"}
LAYOUTS = ("base", "angle1", "angle2", "angle3", "west", "strip", "clusters", "coverage")
OUT = PROJECT / "report" / "layout_study"


def rearrange(points, kind, dataset):
    """原地图包围盒中心固定，角度扰动保留每个点到该中心的半径。"""
    lo, hi = points.min(0), points.max(0)
    c = (lo + hi) / 2
    q = points.copy()
    if kind == "base":
        return q
    if kind.startswith("angle"):
        rng = np.random.default_rng(202600 + int(kind[-1]))
        for j, v in enumerate(points - c):
            for _ in range(1000):
                a = np.deg2rad(rng.uniform(-25, 25))
                p = c + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ v
                if dataset == "loop" and ((p < 0).any() or (p > 50).any()):
                    continue
                others = np.delete(q, j, axis=0)
                if np.linalg.norm(others - p, axis=1).min() >= 1.5:
                    q[j] = p
                    break
            else:
                raise RuntimeError(f"No valid angle for {dataset} {kind} ID {j}")
        np.testing.assert_allclose(np.linalg.norm(q-c, axis=1), np.linalg.norm(points-c, axis=1))
    elif kind == "west":
        q[:, 0] = lo[0] + 0.5 * (points[:, 0] - lo[0])
    elif kind == "strip":
        q[:, 1] = c[1] + 0.35 * (points[:, 1] - c[1])
    elif kind == "clusters":
        quadrant = (points[:, 0] >= c[0]).astype(int) + 2 * (points[:, 1] >= c[1])
        for k in np.unique(quadrant):
            mask = quadrant == k
            center = points[mask].mean(0)
            q[mask] = center + 0.4 * (points[mask] - center)
    else:
        raise ValueError(kind)
    assert np.unique(q, axis=0).shape == points.shape
    return q


def plan_coverage(points, poses):
    """利用已知计划路线离线布点，不使用 SLAM 结果。候选间距 3 m，选中点间距至少 5 m。"""
    lo, hi = points.min(0), points.max(0)
    candidates = np.array([(x, y) for x in np.arange(lo[0], hi[0]+1e-8, 3)
                           for y in np.arange(lo[1], hi[1]+1e-8, 3)])
    distance = np.linalg.norm(poses[:, None, :2] - candidates, axis=2)
    valid = distance.min(0) >= 2
    visible = np.isfinite(projections(poses[::5], candidates)[:, :, 0])
    quality = visible / (1 + (distance[::5] / 15)**2)
    count = np.zeros(len(visible), dtype=int)
    chosen = []
    for _ in points:
        weight = np.array([1, .75, .4, .1, .025])[np.minimum(count, 4)]
        score = (quality * weight[:, None]).sum(0)
        score[~valid] = -np.inf
        j = int(np.argmax(score))
        if score[j] <= 0:
            raise ValueError("Insufficient feasible candidates")
        chosen.append(candidates[j])
        valid &= np.linalg.norm(candidates - candidates[j], axis=1) >= 5
        count += visible[:, j]
    return np.array(chosen)


def longest_gap(mask):
    return max((sum(1 for _ in group) for flag, group in groupby(mask) if flag), default=0)


def run_layout(dataset, kind, seeds, out):
    path = PROJECT / "data" / DATASETS[dataset]
    seq = load_sequence(path)
    prepared = prepare(seq)
    cam, ts, idx, original = prepared
    xy = (plan_coverage(seq.gt_map, seq.gt_poses[idx]) if kind == "coverage"
          else rearrange(seq.gt_map, kind, dataset))
    px = original if kind == "base" else projections(seq.gt_poses[idx], xy)
    visible = np.isfinite(px[:, :, 0])
    if kind == "base":
        mask = np.asarray([sensor == "cam_px" for _, sensor, _ in seq.events])
        np.testing.assert_array_equal(load_associations(path)[mask], np.nonzero(visible)[1])
    n = visible.sum(1)
    distances = np.linalg.norm(seq.gt_poses[idx, None, :2] - xy, axis=2)
    common = dict(dataset=dataset, layout=kind, count=len(xy))
    results, coords = [], []
    out.mkdir(parents=True, exist_ok=True)
    for seed in range(seeds):
        stats, tracks, rms, od, full = evaluate_layout(seq, prepared, xy, px, seed)
        vo_ate = evaluate_poses(od.times, od.poses, seq.gt_times, seq.gt_poses)[0]
        results.append(dict(**common, seed=seed, **stats, vo_ate_m=vo_ate,
                            mapped_pct=100*stats["mapped"]/len(xy),
                            within_2m_pct=100*stats["within_2m"]/len(xy),
                            sparse_pct=100*np.mean(n < 2), longest_sparse_s=longest_gap(n < 2)/cam.rate_hz,
                            mean_range_m=distances[visible].mean()))
        if seed == 0:
            coords = [dict(**common, id=j, x=x, y=y, frames=int(visible[:, j].sum()),
                           closest_m=distances[:, j].min(), rms_m=rms[j])
                      for j, (x, y) in enumerate(xy)]
            write_csv(out / f"{dataset}_{kind}_xy.csv", coords)
            if kind == "base" and dataset == "loop":
                write_csv(out / "loop_tracks.csv", tracks)
                write_csv(out / "loop_trajectory.csv", [
                    dict(t=t, gt_x=p[0], gt_y=p[1], x=q[0], y=q[1])
                    for t, p, q in zip(od.times, seq.gt_poses[np.r_[0, idx]], full, strict=True)])
        print(dataset, kind, seed, round(stats["map_rmse_m"], 3), stats["mapped"], flush=True)
        write_csv(out / f"{dataset}_{kind}_runs.csv", results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "parts")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=LAYOUTS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Positive seed count required")
    for kind in args.layouts:
        for dataset in args.datasets:
            run_layout(dataset, kind, args.seeds, args.out)


if __name__ == "__main__":
    main()
