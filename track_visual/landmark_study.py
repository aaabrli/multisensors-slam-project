"""E8 等量路标位置实验。运行 python -m track_visual.landmark_study。"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .camera_data import CameraFrame, CameraModel, PROJECT
from .visual_odometry import estimate_odometry, build_map
from .bundle_adjustment import local_bundle_adjustment
from .loop_closure import close_loops
from slam_platform import evaluate_poses, load_sequence
from slam_platform.sensors import project_pixel
from slam_platform.spec import STREAM_ID

DATA = PROJECT / "data" / "semi_viral_eee03"
SPACINGS = (7, 8, 9, 10)


def layout(points, spacing):
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    return points.copy() if spacing == 8 else center + (points - center) * (spacing / 8)


def projections(poses, points):
    pixels = np.full((len(poses), len(points), 2), np.nan)
    for k, pose in enumerate(poses):
        for j, point in enumerate(points):
            p = project_pixel(pose, point)
            if p is not None:
                pixels[k, j] = p[:2]
    return pixels


def noise_field(mask, seed, sigma):
    # 先按原序列的可见顺序抽样，再补齐不可见位置。各布局共享相同的 (帧, 路标) 噪声。
    rng = np.random.default_rng(np.random.SeedSequence([STREAM_ID["cam_px"], seed]))
    noise = np.empty((*mask.shape, 2))
    for subset in (mask, ~mask):
        noise[subset] = rng.normal(0, sigma, (int(subset.sum()), 2))
    return noise


def frames_for(pixels, times):
    mask = np.isfinite(pixels[:, :, 0])
    labels = np.nonzero(mask)[1]
    frames, offset = [], 0
    for t, p, keep in zip(times, pixels, mask, strict=True):
        stop = offset + int(keep.sum())
        frames.append(CameraFrame(t, p[keep], np.arange(offset, stop)))
        offset = stop
    return frames, labels


def score_map(points, tracks, labels, truth):
    # 仅在估计完成后用多数票给每个输出点找参考 ID。对同一 ID 的多个轨迹片段等权。
    groups = [[] for _ in truth]
    rows = []
    for tid, point in points.items():
        ids = labels[[o.event_index for o in tracks[tid]]]
        counts = np.bincount(ids, minlength=len(truth))
        j = int(counts.argmax())
        if 2 * counts[j] > len(ids):
            groups[j].append(point[:2])
        else:
            j = -1
        rows.append(dict(track=tid, x=point[0], y=point[1], votes=counts.max(), n=len(ids), id=j))
    # 每个被建出的路标等权。保留碎片的误差，不挑最近的点。
    mse = np.array([np.mean(np.sum((np.asarray(g) - p)**2, axis=1)) if g else np.nan
                    for g, p in zip(groups, truth, strict=True)])
    valid = np.isfinite(mse)
    metrics = dict(map_rmse_m=np.sqrt(mse[valid].mean()) if valid.any() else np.nan,
                   mapped=int(valid.sum()), within_2m=int((mse <= 4).sum()),
                   fragments=len(points), ambiguous=sum(r['id'] < 0 for r in rows))
    return metrics, rows, np.sqrt(mse)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(seq):
    cam = CameraModel.from_meta(seq.meta)
    assert seq.meta["t0"] == 0 and cam.rate_hz == 10
    # 与 group_camera_frames 的 tick / rate_hz 完全相同，时间窗边界依赖浮点比较。
    ts = np.arange(1, int(seq.gt_times[-1] * cam.rate_hz) + 1) / cam.rate_hz
    idx = np.rint(ts / (seq.gt_times[1] - seq.gt_times[0])).astype(int)
    np.testing.assert_allclose(seq.gt_times[idx], ts)
    poses = seq.gt_poses[idx]
    original = projections(poses, seq.gt_map)
    return cam, ts, idx, original


def evaluate_layout(seq, prepared, truth, px, seed):
    cam, ts, idx, original = prepared
    noise = noise_field(np.isfinite(original[:, :, 0]), seed, cam.sigma_px)
    frames, labels = frames_for(px + noise, ts)
    if np.array_equal(truth, seq.gt_map) and seed == 0:
        raw = [(t, z) for t, sensor, z in seq.events if sensor == "cam_px"]
        np.testing.assert_allclose([t for t, _ in raw], np.repeat(ts, [len(f.pixels) for f in frames]))
        measured = np.asarray([z for _, z in raw])
        np.testing.assert_allclose(measured, np.concatenate([f.pixels for f in frames]),
                                   rtol=0, atol=1e-9)
        # 保留存档像素的最后几位，避免跨平台浮点差异影响离散决策。
        for f in frames:
            f.pixels[:] = measured[f.event_indices]

    od = estimate_odometry(cam, frames, seq.gt_poses[0].copy())
    ba, _ = local_bundle_adjustment(cam, od)
    full, _, edges, _ = close_loops(cam, od, ba)
    points, _ = build_map(cam, od.tracks, full, od.times)
    ate, rpe, _ = evaluate_poses(od.times, full, seq.gt_times, seq.gt_poses)
    metrics, rows, rms = score_map(points, od.tracks, labels, truth)
    visible = np.isfinite(px[:, :, 0])
    n = visible.sum(axis=1)
    metrics.update(ate_m=ate, rpe_m=rpe, loops=len(edges), observations=len(labels), frames=len(ts),
                   mean_visible=n.mean(), empty=int((n == 0).sum()), fewer_than_2=int((n < 2).sum()),
                   mean_shared=(visible[1:] & visible[:-1]).sum(axis=1).mean())
    return metrics, rows, rms, od, full


def run(job):
    spacing, seed, out = job
    seq = load_sequence(DATA)
    prepared = prepare(seq)
    _, _, idx, original = prepared
    truth = layout(seq.gt_map, spacing)
    px = original if spacing == 8 else projections(seq.gt_poses[idx], truth)
    metrics, rows, rms, od, full = evaluate_layout(seq, prepared, truth, px, seed)
    visible = np.isfinite(px[:, :, 0])
    if seed == 0:
        write_csv(out / f"landmarks_{spacing}m.csv", [
            dict(id=j, x=x, y=y, frames=visible[:, j].sum(), rms_m=rms[j])
            for j, (x, y) in enumerate(truth)])
        if spacing == 8:
            write_csv(out / "tracks.csv", rows)
            write_csv(out / "trajectory.csv", [
                dict(t=t, gt_x=p[0], gt_y=p[1], x=q[0], y=q[1])
                for t, p, q in zip(od.times, seq.gt_poses[np.r_[0, idx]], full, strict=True)])
    return dict(spacing_m=spacing, seed=seed, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "report" / "e8_landmarks")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, seed, args.out) for seed in range(args.seeds) for s in SPACINGS]
    if args.workers == 1:
        rows = [run(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run, jobs))
    write_csv(args.out / "runs.csv", rows)


if __name__ == "__main__":
    main()
