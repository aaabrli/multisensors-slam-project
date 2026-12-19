"""纯视觉平面里程计。入口只传入标定、像素帧和已知初始位姿。"""

from dataclasses import dataclass
from pathlib import Path
import argparse

import numpy as np

from .camera_data import PROJECT, camera_frames_from_sequence, load_sequence
from .feature_tracker import FeatureTracker
from .image_frontend import ImageFeatureTracker, load_image_camera, load_image_frames
from .planar_geometry import compose, estimate_relative, initialize_point, metric_observations, relative, rotation
from slam_platform import wrap_angle, write_tum


@dataclass
class Odometry:
    times: np.ndarray
    poses: np.ndarray
    tracks: dict
    landmarks: dict
    inliers: np.ndarray
    sources: dict


def build_map(camera, tracks, poses, times):
    by_time = dict(zip(times, poses, strict=True))
    landmarks, sources = {}, {}
    for track_id, observations in tracks.items():
        if len(observations) < 4:
            continue
        samples = [(by_time[item.timestamp], item.pixel) for item in observations]
        point, source = initialize_point(camera, samples)
        if point is not None:
            landmarks[track_id], sources[track_id] = point, source
    return landmarks, sources


def estimate_odometry(camera, frames, initial_pose, t0=0.0, *, tracker=None):
    """相对位姿基线，选过去帧上共视点对齐并累计 SE(2)。

    tracker 用来换成真实图像前端（ImageFeatureTracker）；默认用仿真像素的 FeatureTracker。
    """
    if tracker is None:
        tracker = FeatureTracker(max_distance_px=45.0)
    times = np.array([t0] + [frame.timestamp for frame in frames])
    poses = np.zeros((len(times), 3))
    poses[0] = initial_pose
    inliers = np.zeros(len(times), dtype=int)
    history = []
    rate = camera.rate_hz
    velocity = np.zeros(3)
    for i, frame in enumerate(frames, 1):
        step = tracker.update(frame)
        points = metric_observations(camera, frame.pixels)
        observations = {tid: point for tid, point in zip(step.track_ids, points, strict=True)
                        if np.all(np.isfinite(point))}
        dt = times[i] - times[i - 1]
        # 航向用相邻帧方位变化估计，避免长间隔对齐在转弯时压低旋转量。
        if history:
            previous = history[-1][1]
            nearby = sorted(set(previous) & set(observations))
            if nearby:
                a = np.array([previous[k] for k in nearby])
                b = np.array([observations[k] for k in nearby])
                forward = np.array([velocity[0] * dt, 0.0])
                a -= forward + rotation(velocity[2] * dt) @ camera.t_bc[:2]
                b -= camera.t_bc[:2]
                yaw = wrap_angle(np.arctan2(a[:, 1], a[:, 0]) - np.arctan2(b[:, 1], b[:, 0]))
                turns = yaw[np.abs(wrap_angle(yaw - velocity[2] * dt)) < 0.16]
                if len(turns):
                    velocity[2] = 0.22 * velocity[2] + 0.78 * np.median(turns) / dt
            else:
                velocity[2] *= 0.97
        prediction = compose(poses[i - 1], velocity * dt)
        poses[i] = prediction
        best = None
        for j, earlier in history:
            common = set(earlier) & set(observations)
            if common:
                gap = times[i] - times[j]
                score = min(len(common), 4) * min(gap, 0.8)
                if best is None or score > best[0]:
                    best = score, j, earlier, sorted(common)
        if best is not None:
            _, j, earlier, ids = best
            reference = np.array([earlier[k] for k in ids])
            current = np.array([observations[k] for k in ids])
            prior = relative(poses[j], prediction)
            measured, count = estimate_relative(
                reference, current, prior, pixel_sigma=camera.sigma_px, focal=camera.fy,
                height_gap=camera.landmark_z - camera.t_bc[2], camera_offset=camera.t_bc[:2],
            )
            if count:
                innovation = relative(prediction, compose(poses[j], measured))
                innovation[:2] = np.clip(innovation[:2], -0.4, 0.4)
                innovation[2] = 0.0
                innovation[1] *= 0.20
                poses[i] = compose(prediction, innovation * (0.30 if count > 1 else 0.16))
                inliers[i] = count
                motion = relative(poses[j], poses[i]) / (times[i] - times[j])
                velocity[0] = 0.95 * velocity[0] + 0.05 * motion[0]
        history.append((i, observations))
        if len(history) > round(rate * 1.5):
            history.pop(0)
    landmarks, sources = build_map(camera, tracker.tracks, poses, times)
    return Odometry(times, poses, tracker.tracks, landmarks, inliers, sources)


def run_odometry(directory):
    sequence = load_sequence(directory)
    camera, frames = camera_frames_from_sequence(sequence)
    return camera, estimate_odometry(camera, frames, sequence.gt_poses[0].copy(), sequence.meta["t0"])


def run_image_odometry(directory, *, start=0, stop=None, scale=1, camera_name=None,
                       landmark_z_m=0.0, sigma_px=1.0, initial_pose=None, **options):
    """在真实图像目录上跑 B 线里程计。

    几何仍是平面模型：机体固定在 z = 0，路标落在一张水平面上。真实图像只有满足
    「相机与地面平行、特征落在地面上」才符合这个模型，否则位姿没有几何意义，
    只能用来检查前端是否通。首帧位姿未知，绝对轨迹从零位姿起算。
    """
    camera = load_image_camera(directory, camera_name=camera_name, sigma_px=sigma_px,
                               landmark_z_m=landmark_z_m)
    frames = load_image_frames(directory, start=start, stop=stop, scale=scale, **options)
    if len(frames) < 2:
        raise ValueError("图像里程计至少需要两帧")
    start_pose = np.zeros(3) if initial_pose is None else np.asarray(initial_pose, dtype=float)
    return camera, estimate_odometry(
        camera, frames[1:], start_pose, float(frames[0].timestamp), tracker=ImageFeatureTracker(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "loop_seed0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, result = run_odometry(args.data)
    write_tum(args.out, result.times, result.poses)
    print(f"poses={len(result.times)} landmarks={len(result.landmarks)} "
          f"prediction_only={np.count_nonzero(result.inliers[1:] == 0)}")


if __name__ == "__main__":
    main()
