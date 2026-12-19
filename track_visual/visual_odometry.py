"""纯视觉平面里程计。入口只传入标定、像素帧和已知初始位姿。"""

from dataclasses import dataclass
from pathlib import Path
import argparse

import numpy as np

from .camera_data import PROJECT, camera_frames_from_sequence, load_sequence
from .feature_tracker import FeatureTracker, match_pixels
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
        samples = [(by_time[item.timestamp], item.pixel, item.depth) for item in observations]
        point, source = initialize_point(camera, samples)
        if point is not None:
            landmarks[track_id], sources[track_id] = point, source
    return landmarks, sources


def warp_pixels(camera, pixels, delta):
    """把上一帧像素按机体系增量 delta=[dx, dy, dyaw] 变到当前帧。"""
    pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
    warped = np.array(pixels, copy=True)
    turn = rotation(-float(delta[2]))
    shift = np.asarray(delta[:2], dtype=float)
    for index, pixel in enumerate(pixels):
        point = camera.backproject_plane(np.zeros(3), pixel)
        if point is None:
            continue
        moved = np.r_[turn @ (point[:2] - shift), camera.landmark_z]
        predicted = camera.project(np.zeros(3), moved, require_visible=False)
        if predicted is not None and np.all(np.isfinite(predicted[:2])):
            warped[index] = predicted[:2]
    return warped


def match_with_motion(camera, previous, current, velocity, dt, *, gate_px=40.0):
    """按预测运动以及附近几个转角假设做像素配对，急转时不把轨迹切断。"""
    if len(previous) == 0 or len(current) == 0:
        return np.empty((0, 2), dtype=np.intp), 0.0
    plain = match_pixels(previous, current, 45.0)
    predicted = float(velocity[2] * dt)
    guesses = {predicted}
    for extra in (-0.45, -0.30, -0.15, 0.15, 0.30, 0.45):
        guesses.add(predicted + extra)
    best_matches, best_yaw, best_score = None, predicted, None
    for yaw in guesses:
        delta = np.array([velocity[0] * dt, 0.0, yaw], dtype=float)
        matches = match_pixels(warp_pixels(camera, previous, delta), current, gate_px)
        score = (len(matches), -abs(yaw - predicted))
        if best_score is None or score > best_score:
            best_matches, best_yaw, best_score = matches, yaw, score
    if best_matches is None or len(plain) > len(best_matches):
        return plain, predicted
    return best_matches, best_yaw


def yaw_rate_from_bearings(raw_turns, dt, predicted_rate):
    """由共视点方位变化更新航向角速度。

    路标方位彼此一致时，接受比预测更大的转角。门限按帧，上限 0.55 rad
    （10 Hz 下约 5.5 rad/s），覆盖半仿真轨迹上 0.375 rad/帧的急转。
    不一致时才退回相对预测的窄门限。
    """
    turns = np.asarray(raw_turns, dtype=float)
    if len(turns) == 0 or not np.isfinite(dt) or dt <= 0:
        return float(predicted_rate)
    median = float(np.median(turns))
    agreed = turns[np.abs(wrap_angle(turns - median)) <= 0.12]
    if len(agreed) >= max(1, (len(turns) + 1) // 2) and abs(median) <= 0.55:
        return 0.22 * float(predicted_rate) + 0.78 * float(np.median(agreed)) / dt
    gated = turns[np.abs(wrap_angle(turns - predicted_rate * dt)) <= 0.16]
    if len(gated):
        return 0.22 * float(predicted_rate) + 0.78 * float(np.median(gated)) / dt
    return float(predicted_rate)


def _stationary_pixels(history, now, *, window_s=1.0, min_span_s=0.8, gate_px=4.0):
    """最近约 1 s 的像素几乎不动时，认为机体静止。

    1 px 噪声在单帧上和慢速运动混在一起；累计 1 s 后，静止段中位位移约 2 px，
    1 m/s 巡航约 12 px，用 4 px 分开。
    """
    if len(history) < 2:
        return False
    span = float(now - history[0][0])
    if span < min_span_s or span > window_s + 1e-9:
        return False
    first, last = history[0][1], history[-1][1]
    common = set(first) & set(last)
    if len(common) < 2:
        return False
    shift = [np.linalg.norm(last[key] - first[key]) for key in common]
    return float(np.median(shift)) < gate_px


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
    pixel_history = []
    rate = camera.rate_hz
    velocity = np.zeros(3)
    for i, frame in enumerate(frames, 1):
        dt = float(times[i] - times[i - 1]) if i else 0.0
        if tracker._previous is not None and dt > 0:
            pairs, _ = match_with_motion(
                camera, tracker._previous.pixels, frame.pixels, velocity, dt,
            )
            step = tracker.update(frame, matches=pairs)
        else:
            step = tracker.update(frame)
        points = metric_observations(camera, frame.pixels, frame.depths)
        observations = {tid: point for tid, point in zip(step.track_ids, points, strict=True)
                        if np.all(np.isfinite(point))}
        pixels = {int(tid): np.asarray(uv, dtype=float)
                  for tid, uv in zip(step.track_ids, frame.pixels, strict=True)}
        pixel_history.append((float(times[i]), pixels))
        while pixel_history and times[i] - pixel_history[0][0] > 1.0:
            pixel_history.pop(0)
        dt = times[i] - times[i - 1]
        if _stationary_pixels(pixel_history, times[i]):
            velocity[:] = 0.0
            poses[i] = poses[i - 1]
            history.append((i, observations))
            if len(history) > round(rate * 1.5):
                history.pop(0)
            continue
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
                updated = yaw_rate_from_bearings(yaw, dt, velocity[2])
                # 急转里错误配对会把角速度符号翻过去。一帧内角速度变化超过
                # 2.5 rad/s 的更新丢掉，沿用上一帧的角速度。
                if abs(updated - velocity[2]) <= 2.5:
                    velocity[2] = updated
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
                depth_sigma_scale=(camera.depth_sigma_per_m2 if frame.depths is not None else None),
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
