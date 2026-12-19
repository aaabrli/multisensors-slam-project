"""视觉 BA + IMU 预积分。用惯性传播和双端约束恢复相机时钟上的位姿。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tight_coupled import (WindowReport, _estimate_bias_from_visual, _imu_sample_windows,
                            _preintegrate_windows)
from .visual_imu_ba import solve_keyframes, visual_windows
from slam_platform import load_sequence, wrap_angle
from track_visual.bundle_adjustment import correct_frames
from track_visual.loop_closure import close_loops, optimize_graph
from track_visual.planar_geometry import rotation
from track_visual.visual_odometry import Odometry, run_odometry

ITERATIONS = 50


@dataclass
class VisualData:
    times: np.ndarray
    raw: np.ndarray
    indices: np.ndarray
    windows: list
    nodes: np.ndarray
    edges: list
    local: np.ndarray
    loop: np.ndarray
    vo: Odometry


@dataclass
class Result:
    times: np.ndarray
    poses: np.ndarray
    local: np.ndarray
    indices: np.ndarray
    reports: tuple
    bias_history: np.ndarray
    loop_mode: str
    loop_count: int
    graph_report: object
    iterations: int


def prepare(directory):
    camera, vo = run_odometry(directory)
    local, indices, windows = visual_windows(camera, vo)
    loop, nodes, edges, _ = close_loops(camera, vo, local)
    return VisualData(vo.times, vo.poses, indices, windows, nodes, edges, local, loop, vo)


def propagate(times, indices, keyposes, speeds, intervals, bias):
    """每个相机周期内逐样本积分。三次修正匹配两端位置和速度，航向走最短弧。"""
    poses = np.empty((len(times), 3))
    poses[indices] = keyposes
    for k, (a, b) in enumerate(zip(indices[:-1], indices[1:], strict=True)):
        p = keyposes[k, :2].copy()
        yaw = keyposes[k, 2]
        v = speeds[k].copy()
        last = times[a]
        for frame in range(a + 1, b + 1):
            for sample in intervals[frame - 1]:
                dt = sample.t - last
                turn = (sample.gyro[2] - bias[0]) * dt
                dv = rotation(yaw + 0.5 * turn) @ (sample.accel[:2] - bias[1:]) * dt
                p += (v + 0.5 * dv) * dt
                v += dv
                yaw += turn
                last = sample.t
            if frame < b:
                poses[frame, :2] = p
                poses[frame, 2] = yaw
        duration = times[b] - times[a]
        u = (times[a+1:b] - times[a]) / duration
        dp = keyposes[k+1, :2] - p
        dv = speeds[k+1] - v
        poses[a+1:b, :2] += ((3*u**2 - 2*u**3)[:, None] * dp
                             + duration * (u**3 - u**2)[:, None] * dv)
        poses[a+1:b, 2] = wrap_angle(poses[a+1:b, 2] + u * wrap_angle(keyposes[k+1, 2] - yaw))
    return poses


def fixed_loop(data, local):
    if not data.edges:
        return local.copy(), None
    return optimize_graph(data.windows[0][1].camera, data.times, local, data.nodes, data.edges)


def estimate_initial_speed(sequence, *, window_s=1.0, pixel_gate=4.0, moving_speed=1.0):
    """用开头约 1 s 的像素累计位移判断初速。

    静止段（含 1 px 噪声）1 s 累计中位约 2 px，平台巡航 1 m/s 约 12 px。
    低于门限记 0；高于门限沿用巡航初速。显式传入 initial_speed 时不走这里。
    """
    from track_visual.camera_data import camera_frames_from_sequence
    from track_visual.feature_tracker import FeatureTracker

    _, frames = camera_frames_from_sequence(sequence)
    tracker = FeatureTracker(max_distance_px=45.0)
    first, last = {}, {}
    for frame in frames:
        if frame.timestamp > window_s:
            break
        step = tracker.update(frame)
        for track_id, pixel in zip(step.track_ids, frame.pixels, strict=True):
            key = int(track_id)
            point = np.asarray(pixel, dtype=float)
            first.setdefault(key, point)
            last[key] = point
    common = set(first) & set(last)
    if len(common) < 2:
        return float(moving_speed)
    shift = [np.linalg.norm(last[key] - first[key]) for key in common]
    if float(np.median(shift)) < pixel_gate:
        return 0.0
    return float(moving_speed)


def solve(data, sequence, *, iterations=ITERATIONS, imu_stride=1, gyro_bias=0.,
          accel_bias=(0., 0.), injected_gyro_bias=0., injected_accel_bias=(0., 0.),
          estimate_bias=False, use_imu=True, use_loop=True, loop_mode='redetect', dense=True,
          initial_speed=None):
    idx = data.indices
    bias = np.array([gyro_bias, *accel_bias], dtype=float)
    if use_imu:
        if initial_speed is None:
            initial_speed = estimate_initial_speed(sequence) if sequence is not None else 1.0
        initial_speed = float(initial_speed)
        intervals = _imu_sample_windows(
            sequence, data.times, imu_stride=imu_stride, injected_gyro_bias=injected_gyro_bias,
            injected_accel_bias=injected_accel_bias)
        if estimate_bias:
            bias = _estimate_bias_from_visual(data.times, data.loop if use_loop and loop_mode != 'none' else data.local,
                                              intervals)
        grouped = [tuple(sample for group in intervals[a:b] for sample in group)
                   for a, b in zip(idx[:-1], idx[1:], strict=True)]
        measurements = _preintegrate_windows(sequence, data.times[idx], grouped,
                                              gyro_bias=bias[0], accel_bias=bias[1:])
        poses, speeds, reports = solve_keyframes(data.raw, idx, data.windows, measurements,
                                                 iterations=iterations,
                                                 initial_speed=initial_speed)
        if dense:
            local = propagate(data.times, idx, poses, speeds, intervals, bias)
        else:
            local = correct_frames(data.raw, idx, poses)
    else:
        # 复现 B 的原始 7 次视觉求解和帧间修正，完全不读取惯性测量。
        local = data.local
        reports = [r for _, _, r in data.windows]
        iterations = 7
    if not use_loop:
        loop_mode = "none"
    if loop_mode == "none":
        result, graph, edges = local, None, []
    elif loop_mode == "fixed":
        result, graph = fixed_loop(data, local)
        edges = data.edges
    elif loop_mode == "redetect":
        # 使用当前局部解重建几何关系，保留 B 的特征轨迹、检测规则和图优化器。
        result, _, edges, graph = close_loops(data.windows[0][1].camera, data.vo, local)
    else:
        raise ValueError(f"未知回环模式 {loop_mode}")
    windows = tuple(WindowReport(int(idx[start]), int(idx[start + len(p.poses)-1])+1,
                                 sum(f.kind in ("cam_px", "cam_depth") for f in p.factors),
                                 len(p.points), report)
                    for (start, p, _), report in zip(data.windows, reports, strict=True))
    return Result(data.times, result, local, idx, windows, bias[None, :] if use_imu else np.empty((0, 3)),
                  loop_mode, len(edges), graph, iterations)


def estimate(directory, *, prepared=None, **options):
    data, sequence = prepared if prepared is not None else (prepare(directory), load_sequence(directory))
    return solve(data, sequence, **options), sequence
