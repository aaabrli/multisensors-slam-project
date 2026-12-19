"""复现 B 的局部 BA，按需在同一个最小二乘问题内加入 IMU 因子。"""
from __future__ import annotations

import numpy as np

from .tight_coupled import _initial_states
from .vio_factors import imu_factor, sqrt_information
from track_visual import bundle_adjustment as ba
from track_visual.lsq import least_squares
from track_visual.planar_geometry import compose, initialize_point, relative, rotation


def solve_window(problem, measurements=None, velocity=None, *, iterations=7, initial_speed=1.0):
    """始终保留 B 的 between、cam_px 与 cam_depth。测量为空时只优化位姿和路标。

    `initial_speed` 是 IMU 组的初速度假设：窗口内各帧的初始速度由它生成，第一帧随后被传入的
    `velocity` 覆盖。默认 1.0 与实现里写死的初速度一致，逐窗口都按同一个假设初始化。
    """
    poses = np.asarray(problem.poses)
    use_imu = measurements is not None
    if use_imu:
        if len(measurements) != len(poses) - 1 or velocity is None:
            raise ValueError("每对关键帧需要一段预积分，第一帧需要给定速度")
        state = _initial_states(np.asarray(problem.timestamps), poses, float(initial_speed))
        state[0, 3:] = velocity
        inertial = [(m, sqrt_information(m.covariance[:5, :5], eigenvalue_floor=1e-10))
                    for m in measurements]
    else:
        state = poses
        inertial = []

    dim = state.shape[1]
    split = (len(state) - 1) * dim
    ids = sorted(problem.points)
    columns = {k: split + 2 * i for i, k in enumerate(ids)}
    initial = np.concatenate([state[1:].ravel(), *(problem.points[k] for k in ids)])
    rows = sum(len(f.z) for f in problem.factors) + 5 * len(inertial)

    def unpack(x):
        return (np.vstack((state[0], x[:split].reshape(-1, dim))),
                {k: x[col:col + 2] for k, col in columns.items()})

    def linearize(x):
        states, points = unpack(x)
        r = np.empty(rows)
        J = np.zeros((rows, len(x)))
        offset = 0
        for f in problem.factors:
            a, b = f.nodes
            block = slice(offset, offset + len(f.z))
            offset = block.stop
            try:
                residual, left, right = problem._block(f, states[:, :3], points)
            except ValueError:
                return np.full(rows, np.inf), J
            r[block] = residual
            if a:
                col = dim * (a - 1)
                J[block, col:col + 3] = left
            if f.kind in ("cam_px", "cam_depth"):
                col = columns[b]
                J[block, col:col + 2] = right
            elif b:
                col = dim * (b - 1)
                J[block, col:col + 3] = right
        for i, (measurement, white) in enumerate(inertial):
            block = slice(offset, offset + 5)
            offset += 5
            residual, left, right = imu_factor(states[i], states[i + 1], measurement)
            r[block] = white @ residual
            if i:
                J[block, (i - 1)*dim:i*dim] = white @ left
            J[block, i*dim:(i + 1)*dim] = white @ right
        return r, J

    solution, report = least_squares(linearize, initial, iters=iterations, split=split)
    states, _ = unpack(solution)
    states[:, 2] = [ba.wrap_angle(angle) for angle in states[:, 2]]
    return states, report


def visual_windows(camera, vo):
    """沿用 B 的窗口边界、筛点规则和权重，保存优化前的视觉问题供两组共用。"""
    indices = ba.keyframe_indices(vo.times, camera.rate_hz, step_s=0.5)
    raw = vo.poses[indices]
    poses = raw.copy()
    key = {vo.times[idx]: i for i, idx in enumerate(indices)}
    tracks = {tid: [(key[o.timestamp], o.pixel, o.depth) for o in obs if o.timestamp in key]
              for tid, obs in vo.tracks.items()}
    covariance = np.eye(2) * max(camera.sigma_px, 0.5)**2
    gate = max(6, 6 * camera.sigma_px)
    previous = 0
    windows = []
    for start in range(0, len(indices) - 1, 6):
        end = min(start + 15, len(indices))
        for i in range(previous + 1, end):
            poses[i] = compose(poses[previous], relative(raw[previous], raw[i]))
        problem = ba.BatchEstimator(camera)
        for i in range(start, end):
            j = problem.add_pose(vo.times[indices[i]], poses[i])
            if j:
                problem.add_factor("between", (j - 1, j), relative(raw[i - 1], raw[i]),
                                   np.diag([0.24, 0.065, 0.06])**2)
        for tid, obs in tracks.items():
            inside = [(i, uv, depth) for i, uv, depth in obs if start <= i < end]
            if len(inside) < 2:
                continue
            point, _ = initialize_point(camera, [(poses[i], uv, depth) for i, uv, depth in inside])
            if point is None:
                continue
            pixels = []
            for i, uv, depth in inside:
                pred = camera.project(poses[i], point, require_visible=False)
                if pred is not None and np.linalg.norm(uv - pred[:2]) <= gate:
                    pixels.append((i - start, uv, depth))
            if len(pixels) >= 2:
                problem.add_point(tid, point[:2])
                for j, uv, depth in pixels:
                    problem.add_factor("cam_px", (j, tid), uv, covariance)
                    variance = camera.depth_variance(depth) if depth is not None else None
                    if variance is not None:
                        problem.add_factor("cam_depth", (j, tid), np.array([depth]),
                                           np.array([[variance]]))
        result, report = solve_window(problem)
        windows.append((start, problem, report))
        poses[start:end] = result
        previous = end - 1
        if end == len(indices):
            break
    return ba.correct_frames(vo.poses, indices, poses), indices, windows


def solve_keyframes(raw, indices, windows, measurements=None, *, iterations=7, initial_speed=1.0):
    """在同一视觉窗口坐标系内求解，再拼接到开启组自己的首帧位姿。"""
    poses = raw[indices].copy()
    if measurements is not None:
        speeds = np.empty((len(indices), 2))
        speeds[0] = initial_speed * (rotation(poses[0, 2]) @ np.array([1., 0.]))
    reports = []
    for start, problem, _ in windows:
        end = start + len(problem.poses)
        # 局部坐标系相差一个 SE(2) 刚体变换。首帧速度随坐标系旋转。
        origin = problem.poses[0]
        anchor = poses[start].copy()
        if measurements is None:
            states, report = solve_window(problem, iterations=iterations)
        else:
            rot = rotation(anchor[2] - origin[2])
            states, report = solve_window(problem, measurements[start:end-1], rot.T @ speeds[start],
                                          iterations=iterations, initial_speed=initial_speed)
            speeds[start:end] = states[:, 3:] @ rot.T
        poses[start:end] = [compose(anchor, relative(origin, x[:3])) for x in states]
        reports.append(report)
    return poses, speeds if measurements is not None else None, reports


def replay(raw, indices, windows, measurements=None, *, iterations=7):
    poses, _, reports = solve_keyframes(raw, indices, windows, measurements, iterations=iterations)
    return ba.correct_frames(raw, indices, poses), reports
