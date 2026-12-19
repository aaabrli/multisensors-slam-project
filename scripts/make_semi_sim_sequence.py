"""把一条真实轨迹变成平台的半仿真序列：轨迹真实、传感器是平台模型。

输入是 NTU VIRAL `eee_03` 的 Leica 真值（`gt.tum`，只有位置、20 Hz、没有姿态）。
输出是平台格式的序列目录（`sequence.npz` / `associations.npz` / `gt.tum` / `meta.json`），
可以直接喂给 A/B/C 三条线的入口和平台的 `evaluate`。

处理步骤：

1. 位置压平到 z = 0，按时间重采样到平台的 100 Hz 均匀细网格（`times = k * DT`）。
   真实真值在 0.01 s 尺度上的定位噪声与被测运动同量级，所以先做零相位高斯平滑。
2. 航向由平滑轨迹的中心差分给出（真值没有姿态）：中心差分的弦方向就是等曲率段的
   切线方向；弦长过小（静止）时沿用上一帧航向。
3. 路标真实数据里没有，按「沿真实轨迹两侧的走廊」用规则栅格人工摆放，间距与可见数
   按 `--spacing` 等参数调，使每次扫描的可见路标数与 `data/loop_seed0` 同量级。
4. 传感器事件全部交给 `slam_platform.sensors.sample_sensors` 生成，速率、噪声、
   视场与 `data/loop_seed0` 是同一套模型。

因此这个序列不是公开数据集对照，是「真实轨迹 + 模型传感器」的半仿真。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform.conventions import advance_raw, propagate_unicycle, wrap_angle  # noqa: E402
from slam_platform.sensors import project_pixel, sample_sensors  # noqa: E402
from slam_platform.sequence import Sequence, _meta, save_sequence  # noqa: E402
from slam_platform.spec import DT, IMU_HZ, LANDMARK_Z, SENSOR_IDS, CameraSpec, LidarSpec  # noqa: E402
from slam_platform.world import GroundTruth  # noqa: E402

DEFAULT_GT = PROJECT / "data" / "ntu_viral" / "eee_03" / "gt.tum"
DEFAULT_OUT = PROJECT / "data" / "semi_viral_eee03"


def load_ground_truth(path):
    """读真值轨迹，返回 (时间戳, xy)。兼容 4 列 (t,x,y,z) 与 8 列 TUM 两种写法。"""
    table = np.loadtxt(path)
    if table.ndim != 2 or table.shape[1] < 4:
        raise ValueError(f"{path} 不是轨迹文件")
    return table[:, 0], table[:, 1:3]


def gaussian_kernel(sigma):
    radius = max(1, int(round(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def gaussian_smooth(values, sigma):
    """零相位高斯平滑，边缘按端点延拓，避免边界被拉向零。一维输入返回一维。"""
    series = np.asarray(values, dtype=float)
    one_dimensional = series.ndim == 1
    if one_dimensional:
        series = series[:, None]
    kernel = gaussian_kernel(sigma)
    radius = kernel.size // 2
    padded = np.pad(series, ((radius, radius), (0, 0)), mode="edge")
    columns = [np.convolve(padded[:, i], kernel, mode="valid") for i in range(series.shape[1])]
    smoothed = np.stack(columns, axis=1)
    return smoothed[:, 0] if one_dimensional else smoothed


def resample_path(stamps, xy, *, duration=None):
    """把任意采样的轨迹重采样到平台的 100 Hz 细网格。"""
    times = stamps - stamps[0]
    span = float(times[-1]) if duration is None else float(duration)
    steps = int(round(span / DT))
    grid = np.arange(steps + 1, dtype=float) * DT
    return grid, np.column_stack([np.interp(grid, times, xy[:, 0]), np.interp(grid, times, xy[:, 1])])


def arc_length_offsets(travelled, half):
    """对每个采样找「沿轨迹前后各 half 米」的索引。"""
    back = np.searchsorted(travelled, travelled - half, side="left")
    forward = np.searchsorted(travelled, travelled + half, side="right") - 1
    last = len(travelled) - 1
    return np.clip(back, 0, last), np.clip(forward, 0, last)


def _smoothed(values, kernel, radius):
    return np.convolve(np.pad(values, radius, mode="edge"), kernel, mode="valid")


def interpolate_gaps(values):
    """把 NaN 段按两侧端点线性插值，两端用最近值补齐。

    航向在长时间静止段里不可观测，插值把它摊到整段时长上，避免在静止段两端
    出现一个采样点上的航向跳变。
    """
    known = np.isfinite(values)
    if not known.any():
        return np.zeros(len(values))
    index = np.arange(len(values))
    return np.interp(index, index[known], values[known])


def path_heading(xy, *, window=0.6, smooth_sigma=10.0, min_coverage=0.5):
    """由位置求航向（弧度，不折返）。

    方向取「沿轨迹前后各半个弧长窗口」的弦方向。弧长窗口把位置噪声的影响压到约
    noise/window，而且不随速度快慢切换基线；掉头一类的方向反转会随车走过的弧长
    平滑展开，不会变成一个采样点上的跳变。走过的弧长不足 min_coverage 倍窗口的
    采样（静止、首尾）沿用上一帧航向。平滑按弦长平方加权。
    """
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    travelled = np.concatenate([[0.0], np.cumsum(step)])
    half = 0.5 * float(window)
    back, forward = arc_length_offsets(travelled, half)
    delta = xy[forward] - xy[back]
    chord = np.linalg.norm(delta, axis=1)
    valid = (travelled[forward] - travelled[back]) >= float(min_coverage) * float(window)

    direction = np.zeros(len(xy))
    direction[valid] = np.arctan2(delta[valid, 1], delta[valid, 0])
    index = np.where(valid, np.arange(len(xy)), 0)
    first = int(np.argmax(valid)) if valid.any() else 0
    index[first:] = np.maximum.accumulate(index[first:])
    theta = np.unwrap(direction[index])

    weight = np.where(valid, chord ** 2, 0.0)
    kernel = gaussian_kernel(smooth_sigma)
    radius = kernel.size // 2
    denominator = _smoothed(weight, kernel, radius)
    numerator = _smoothed(theta * weight, kernel, radius)
    averaged = np.where(denominator > 1e-12, numerator / np.maximum(denominator, 1e-12), np.nan)
    return interpolate_gaps(averaged), valid


def decimate(xy, *, step):
    """按弧长抽稀折线，供点到折线距离计算使用。"""
    keep = [0]
    travelled = 0.0
    for index in range(1, len(xy)):
        travelled += float(np.linalg.norm(xy[index] - xy[index - 1]))
        if travelled >= step:
            keep.append(index)
            travelled = 0.0
    if keep[-1] != len(xy) - 1:
        keep.append(len(xy) - 1)
    return xy[keep]


def polyline_distance(points, nodes):
    """点到折线的最近距离，(N,2) 与 (S,2) 返回 (N,)。"""
    starts = nodes[:-1]
    segment = nodes[1:] - starts
    length2 = np.maximum((segment ** 2).sum(axis=1), 1e-12)
    delta = points[:, None, :] - starts[None, :, :]
    ratio = np.clip((delta * segment[None, :, :]).sum(axis=2) / length2[None, :], 0.0, 1.0)
    closest = starts[None, :, :] + ratio[:, :, None] * segment[None, :, :]
    return np.linalg.norm(points[:, None, :] - closest, axis=2).min(axis=1)


def corridor_landmarks(xy, *, spacing, min_distance, max_distance, margin=4.0):
    """沿轨迹两侧走廊摆规则栅格路标：到轨迹折线的距离落在给定区间内的点保留。"""
    nodes = decimate(xy, step=0.5)
    low = xy.min(axis=0) - (max_distance + margin)
    high = xy.max(axis=0) + (max_distance + margin)
    xs = np.arange(low[0], high[0] + spacing, spacing)
    ys = np.arange(low[1], high[1] + spacing, spacing)
    grid = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    distance = polyline_distance(grid, nodes)
    keep = (distance >= min_distance) & (distance <= max_distance)
    return np.ascontiguousarray(grid[keep])


def integrate_path(start, theta0, speed, rate):
    """用平台的推进公式把 (Δs, Δθ) 积成位姿序列，返回的航向未折角。"""
    poses = np.zeros((len(speed), 3))
    poses[0] = [float(start[0]), float(start[1]), float(theta0)]
    for index in range(1, len(speed)):
        poses[index] = advance_raw(poses[index - 1], speed[index] * DT, rate[index] * DT, 1.0)
    return poses


def build_ground_truth(times, xy, theta_raw):
    """组装平台真值：区间弧长由真实轨迹的弦长换算，位姿由平台自己的弧积分给出。

    平台的推进是恒定角速度的精确弧，位移不是弦长而是弧长（差一个
    (Δθ/2)/sin(Δθ/2) 因子），而且弧的方向是 (θ_{k−1}+θ_k)/2。直接拿真实轨迹的弦
    去当 (Δs, Δθ) 会在整条轨迹上累积约 0.6 m 的系统差；让平台自己积出真值位姿，
    回放就逐点一致，代价是生成轨迹与输入轨迹有约 0.5% 的偏离，偏离量在 main 里打印。
    """
    chord = np.zeros(len(xy))
    chord[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    rate = np.zeros(len(xy))
    rate[1:] = np.diff(theta_raw) / DT
    half = 0.5 * rate * DT
    factor = np.ones_like(half)
    curved = np.abs(half) > 1e-9
    factor[curved] = half[curved] / np.sin(half[curved])
    speed = chord * factor / DT
    raw = integrate_path(xy[0], theta_raw[0], speed, rate)
    unwrapped = raw[:, 2].copy()
    raw[:, 2] = wrap_angle(raw[:, 2])
    return GroundTruth(times=times, poses=raw, theta_raw=unwrapped, v_step=speed, w_step=rate)


def replay_wheel(poses, speed, rate):
    """按平台的 propagate_unicycle 用自造的 (Δs, Δθ) 回放，返回逐点位姿。"""
    out = np.zeros((len(poses), 3))
    out[0] = poses[0]
    for index in range(1, len(poses)):
        out[index] = propagate_unicycle(out[index - 1], speed[index] * DT, rate[index] * DT)
    return out


def visible_counts(poses, landmarks, *, rate_hz, kind):
    """按平台的口径统计每个采样时刻的可见路标数，用来和 data/loop_seed0 比难度。"""
    step = int(round(IMU_HZ / rate_hz))
    lidar = LidarSpec()
    counts = []
    for index in range(step, len(poses), step):
        pose = poses[index]
        if kind == "lidar":
            distance = np.linalg.norm(landmarks - pose[:2], axis=1)
            counts.append(int(np.count_nonzero((distance >= lidar.min_range) & (distance <= lidar.max_range))))
        else:
            counts.append(sum(1 for point in landmarks if project_pixel(pose, point, LANDMARK_Z) is not None))
    return np.array(counts)


def describe(counts):
    return (f"中位 {np.median(counts):.0f}、均值 {counts.mean():.2f}、"
            f"最小 {counts.min()}、最大 {counts.max()}")


def reference_counts(directory):
    """读 data/loop_seed0 一类的序列，给出同一口径的可见数，作为难度参照。"""
    payload = np.load(Path(directory) / "sequence.npz", allow_pickle=False)
    poses = payload["gt_pose"]
    landmarks = payload["gt_map"]
    return {
        "frames": int(poses.shape[0]),
        "lidar": describe(visible_counts(poses, landmarks, rate_hz=LidarSpec().rate_hz, kind="lidar")),
        "camera": describe(visible_counts(poses, landmarks, rate_hz=CameraSpec().rate_hz, kind="camera")),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="真实轨迹 + 平台传感器的半仿真序列")
    parser.add_argument("--gt", default=str(DEFAULT_GT), help="输入真值轨迹")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="输出序列目录")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ideal", action="store_true",
                        help="关闭传感器噪声，生成无噪声对照序列（默认打开噪声）")
    parser.add_argument("--smooth-sigma", type=float, default=20.0, help="位置平滑的高斯 sigma（采样点）")
    parser.add_argument("--heading-sigma", type=float, default=10.0, help="航向平滑的高斯 sigma（采样点）")
    parser.add_argument("--heading-window", type=float, default=0.6,
                        help="航向的弧长窗口 [m]：取沿轨迹前后各半窗的弦方向")
    parser.add_argument("--heading-coverage", type=float, default=0.5,
                        help="弧长覆盖不足该比例窗口的采样视为方向无定义（沿用上一帧）")
    parser.add_argument("--spacing", type=float, default=10.0, help="走廊路标栅格间距 [m]")
    parser.add_argument("--min-distance", type=float, default=3.0, help="路标到轨迹的最小距离 [m]")
    parser.add_argument("--max-distance", type=float, default=22.0, help="路标到轨迹的最大距离 [m]")
    parser.add_argument("--duration", type=float, default=None, help="只取轨迹前若干秒")
    parser.add_argument("--compare", default=str(PROJECT / "data" / "loop_seed0"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    gt_path = Path(args.gt)
    stamps, raw_xy = load_ground_truth(gt_path)
    times, xy = resample_path(stamps, raw_xy, duration=args.duration)
    xy = gaussian_smooth(xy, args.smooth_sigma)
    theta_raw, valid = path_heading(xy, window=args.heading_window, smooth_sigma=args.heading_sigma,
                                    min_coverage=args.heading_coverage)
    ground_truth = build_ground_truth(times, xy, theta_raw)
    landmarks = corridor_landmarks(xy, spacing=args.spacing, min_distance=args.min_distance,
                                   max_distance=args.max_distance)

    noise = not args.ideal
    events, associations = sample_sensors(
        ground_truth, landmarks, seed=args.seed, sensors=SENSOR_IDS, noise=noise,
    )
    meta = _meta(args.seed, noise, SENSOR_IDS)
    meta["dataset"] = "semi_viral_eee03"
    meta["world_size_m"] = float(np.max(xy.max(axis=0) - xy.min(axis=0)))
    meta["source"] = {
        "kind": "semi_simulation",
        "trajectory": str(gt_path.relative_to(PROJECT)).replace("\\", "/"),
        "trajectory_sha256": hashlib.sha256(gt_path.read_bytes()).hexdigest(),
        "note": "轨迹来自公开数据集，传感器事件由平台模型生成，不是公开数据集对照",
        "landmark_layout": f"corridor grid spacing={args.spacing} m, distance={args.min_distance}-{args.max_distance} m",
        "smooth_sigma_samples": args.smooth_sigma,
        "heading_window_m": args.heading_window,
        "heading_coverage": args.heading_coverage,
    }
    height, width = ground_truth.poses.shape
    sequence = Sequence(events, ground_truth.poses, landmarks, ground_truth.times,
                        meta, associations)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    save_sequence(sequence, output)
    (output / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    path_length = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    moving = ground_truth.v_step > 0.05
    print(f"输入 {gt_path.name}：{len(stamps)} 行，压平后 {height} 个 100 Hz 采样点，"
          f"时长 {times[-1]:.1f} s，路径长 {path_length:.2f} m")
    print(f"运动：速度中位 {np.median(ground_truth.v_step[moving]):.3f} m/s、"
          f"最大 {ground_truth.v_step.max():.3f} m/s；静止采样占 {(~moving).mean():.1%}；"
          f"角速度最大 {np.abs(ground_truth.w_step).max():.3f} rad/s、"
          f"99.9 分位 {np.percentile(np.abs(ground_truth.w_step), 99.9):.3f} rad/s、"
          f"超过 1.5 rad/s 的采样 {int((np.abs(ground_truth.w_step) > 1.5).sum())} 个")
    print(f"航向：方向无定义（弧长覆盖 < {args.heading_coverage:.0%}×{args.heading_window} m）的采样 "
          f"{int((~valid).sum())} 个；总转角 "
          f"{np.degrees(np.abs(np.diff(theta_raw)).sum()):.0f}°、净转角 "
          f"{np.degrees(theta_raw[-1] - theta_raw[0]):.0f}°")
    print(f"路标：{len(landmarks)} 个，"
          f"到轨迹距离中位 {np.median(polyline_distance(landmarks, decimate(xy, step=0.5))):.2f} m")
    print(f"传感器：事件 {len(events)} 条，真值 {height} 行，"
          f"关联 {0 if associations is None else associations.shape[0]} 条")
    print(f"可见路标（本次序列）：激光 {describe(visible_counts(ground_truth.poses, landmarks, rate_hz=LidarSpec().rate_hz, kind='lidar'))}")
    print(f"可见路标（本次序列）：相机 {describe(visible_counts(ground_truth.poses, landmarks, rate_hz=CameraSpec().rate_hz, kind='camera'))}")
    if args.compare and (Path(args.compare) / "sequence.npz").exists():
        reference = reference_counts(args.compare)
        print(f"参照 {Path(args.compare).name}：{reference['frames']} 帧，"
              f"激光 {reference['lidar']}，相机 {reference['camera']}")
    drift = np.linalg.norm(ground_truth.poses[:, :2] - xy, axis=1)
    print(f"生成轨迹与输入轨迹的偏离：最大 {drift.max():.3f} m、末点 {drift[-1]:.3f} m"
          f"（占路径长 {drift[-1] / path_length:.2%}）")
    replay = replay_wheel(ground_truth.poses, ground_truth.v_step, ground_truth.w_step)
    gap = np.linalg.norm(replay[:, :2] - ground_truth.poses[:, :2], axis=1)
    print(f"轮速回放（propagate_unicycle 逐点推进 {height - 1} 步）：与真值位置差 "
          f"最大 {gap.max():.2e} m、末点 {gap[-1]:.2e} m；区间弧长合计 "
          f"{(ground_truth.v_step * DT).sum():.2f} m、路径长 {path_length:.2f} m")
    print(f"写出 {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
