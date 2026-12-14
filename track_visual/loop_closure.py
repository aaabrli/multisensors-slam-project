"""通过相距较久的关键帧几何识别回环，再优化二维位姿图。"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .bundle_adjustment import BatchEstimator, correct_frames, keyframe_indices
from .planar_geometry import relative, rigid_fit, rotation
from .visual_odometry import build_map


@dataclass(frozen=True)
class LoopEdge:
    first: int
    second: int
    delta: np.ndarray
    inliers: int
    error_m: float


def _correspondences(reference, current, pose, gate):
    transformed = current @ rotation(pose[2]).T + pose[:2]
    d = np.linalg.norm(reference[:, None, :] - transformed[None, :, :], axis=2)
    rows = np.arange(len(reference))
    cols = np.argmin(d, axis=1)
    keep = (np.argmin(d, axis=0)[cols] == rows) & (d[rows, cols] <= gate)
    return rows[keep], cols[keep]


def verify_geometry(reference, current, prior, *, min_points=4):
    """用候选点对求相对位姿，双向最近邻复核一对一支持。

    参考与当前点集均在各自关键帧机体系中，输出当前帧到参考帧的 SE(2)。
    """
    if min(len(reference), len(current)) < min_points:
        return None
    predicted = current @ rotation(prior[2]).T + prior[:2]
    d = np.linalg.norm(reference[:, None, :] - predicted[None, :, :], axis=2)
    candidates = [prior]
    plausible = np.argwhere(d < 4.0)
    for (i, j), (k, l) in combinations(plausible, 2):
        if i == k or j == l:
            continue
        a, b = reference[[i, k]], current[[j, l]]
        span_a, span_b = np.linalg.norm(a[0] - a[1]), np.linalg.norm(b[0] - b[1])
        if min(span_a, span_b) < 1.5 or abs(span_a - span_b) > 0.9:
            continue
        seed = rigid_fit(a, b, np.ones(2))
        correction = relative(prior, seed)
        if abs(correction[2]) < 0.28 and np.linalg.norm(correction[:2]) < 5.0:
            candidates.append(seed)
    best, best_quality = None, None
    for candidate in candidates:
        rows, cols = _correspondences(reference, current, candidate, 0.85)
        if len(rows) < min_points:
            continue
        a, b = reference[rows], current[cols]
        spread = np.linalg.svd(a - np.mean(a, axis=0), compute_uv=False)
        if spread[-1] < 0.7:
            continue  # 近共线或拥挤结构容易发生错误闭环。
        fit = rigid_fit(a, b, np.ones(len(a)))
        if fit is None:
            continue
        rows, cols = _correspondences(reference, current, fit, 0.75)
        if len(rows) < min_points:
            continue
        residual = reference[rows] - (current[cols] @ rotation(fit[2]).T + fit[:2])
        rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
        quality = (-len(rows), rms)
        if rms < 0.48 and (best_quality is None or quality < best_quality):
            best, best_quality = (fit, len(rows), rms), quality
    return best


def detect_loops(camera, odometry, poses, indices):
    # 只用已有图像轨迹重建局部几何签名，不读取回环时刻、地图标签或轨迹真值。
    landmarks, _ = build_map(camera, odometry.tracks, poses, odometry.times)
    node_for_time = {odometry.times[idx]: node for node, idx in enumerate(indices)}
    signatures = [[] for _ in indices]
    key_poses = poses[indices]
    for tid, point in landmarks.items():
        for obs in odometry.tracks[tid]:
            node = node_for_time.get(obs.timestamp)
            if node is None:
                continue
            prediction = camera.project(key_poses[node], point, require_visible=False)
            if prediction is not None and np.linalg.norm(prediction[:2] - obs.pixel) < 5.0:
                pose = key_poses[node]
                signatures[node].append(rotation(pose[2]).T @ (point[:2] - pose[:2]))
    signatures = [np.asarray(points).reshape(-1, 2) for points in signatures]
    accepted = []
    for j, current in enumerate(signatures):
        if len(current) < 4:
            continue
        best = None
        for i, reference in enumerate(signatures[:j]):
            if odometry.times[indices[j]] - odometry.times[indices[i]] < 18 or len(reference) < 4:
                continue
            prior = relative(key_poses[i], key_poses[j])
            if np.linalg.norm(prior[:2]) > 6.0 or abs(prior[2]) > 0.45:
                continue
            verified = verify_geometry(reference, current, prior)
            if verified is not None:
                edge = LoopEdge(i, j, *verified)
                if best is None or (-edge.inliers, edge.error_m) < (-best.inliers, best.error_m):
                    best = edge
        if best is not None:
            accepted.append(best)
    # 相邻帧的约束误差相关，保留每个时间邻域最可靠的一条。
    selected = []
    for edge in sorted(accepted, key=lambda e: (-e.inliers, e.error_m)):
        if all(abs(odometry.times[indices[edge.second]] - odometry.times[indices[e.second]]) > 4
               for e in selected):
            selected.append(edge)
    return sorted(selected, key=lambda edge: edge.second)


def optimize_graph(camera, times, poses, indices, edges):
    problem = BatchEstimator(camera)
    nodes = poses[indices]
    for j, (index, pose) in enumerate(zip(indices, nodes, strict=True)):
        problem.add_pose(times[index], pose)
        if j:
            z = relative(nodes[j - 1], pose)
            problem.add_factor("between", (j - 1, j), z, np.diag([0.16, 0.10, 0.025])**2)
    for edge in edges:
        sigma = max(0.18, edge.error_m)
        R = np.diag([sigma, sigma, 0.025 + sigma / 15])**2
        problem.add_factor("between", (edge.first, edge.second), edge.delta, R)
    report = problem.solve(iters=15, solver="dense")
    return correct_frames(poses, indices, np.asarray(problem.poses)), report


def close_loops(camera, odometry, poses):
    indices = keyframe_indices(odometry.times, camera.rate_hz, step_s=1.0)
    edges = detect_loops(camera, odometry, poses, indices)
    if not edges:
        return poses, indices, edges, None
    corrected, report = optimize_graph(camera, odometry.times, poses, indices, edges)
    return corrected, indices, edges, report
