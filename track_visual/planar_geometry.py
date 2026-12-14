"""固定高度平面上的米制两帧几何。"""

from itertools import combinations

import numpy as np

from .camera_model import CameraModel
from .camera_data import wrap_angle


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def compose(pose, delta):
    """把后续机体系相对位姿合成到当前世界系。"""
    return np.r_[pose[:2] + rotation(pose[2]) @ delta[:2], wrap_angle(pose[2] + delta[2])]


def relative(reference, pose):
    return np.r_[rotation(reference[2]).T @ (pose[:2] - reference[:2]),
                 wrap_angle(pose[2] - reference[2])]


def metric_observations(camera: CameraModel, pixels):
    """以本帧机体系为参考，与已知高度平面求交。掠射和远点的深度置信度较低。"""
    local = np.full((len(pixels), 2), np.nan)
    for i, uv in enumerate(pixels):
        point = camera.backproject_plane(np.zeros(3), uv)
        if point is not None and np.linalg.norm(point[:2]) <= 1.3 * camera.max_range_m:
            local[i] = point[:2]
    return local


def rigid_fit(reference, current, weight):
    """加权二维刚体对齐，求使 p_ref ≈ R @ p_cur + t 的旋转和平移。"""
    a, b = np.average(reference, axis=0, weights=weight), np.average(current, axis=0, weights=weight)
    x, y = current - b, reference - a
    dot = np.sum(weight * np.sum(x * y, axis=1))
    cross = np.sum(weight * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]))
    if np.hypot(dot, cross) < 1e-8:
        return None
    yaw = np.arctan2(cross, dot)
    return np.r_[a - rotation(yaw) @ b, yaw]


def estimate_relative(reference, current, prior, *, pixel_sigma, focal, height_gap, camera_offset):
    """从最小两点刚体假设中选内点，退化时保留预测航向。"""
    if len(reference) == 0:
        return prior.copy(), 0
    # 由 z = C / (v-c_y) 可知深度方差随距离快速增长。
    depth = np.maximum(np.linalg.norm(reference, axis=1), np.linalg.norm(current, axis=1))
    uncertainty = 0.08 + max(pixel_sigma, 0.05) * depth**2 / (max(abs(height_gap), 1e-6) * focal)
    weight = 1.0 / uncertainty**2
    candidates = [prior]
    if len(reference) == 1:
        # 单点借助预测平移修正航向，扣除两时刻的相机外参平移。
        a = reference[0] - prior[:2] - rotation(prior[2]) @ camera_offset
        b = current[0] - camera_offset
        yaw_error = wrap_angle(np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0]) - prior[2])
        yaw = wrap_angle(prior[2] + np.clip(yaw_error, -0.25, 0.25))
        shift = reference[0] - rotation(yaw) @ current[0]
        confidence = min(0.65, weight[0] * 0.24)
        return np.r_[prior[:2] + confidence * (shift - prior[:2]), yaw], 1
    for i, j in combinations(range(len(reference)), 2):
        rows = [i, j]
        candidate = rigid_fit(reference[rows], current[rows], weight[rows])
        if candidate is not None:
            candidates.append(candidate)
    best, best_inliers, best_score = prior, np.zeros(len(reference), dtype=bool), np.inf
    for candidate in candidates:
        delta = relative(prior, candidate)
        error = np.linalg.norm(current @ rotation(candidate[2]).T + candidate[:2] - reference, axis=1)
        norm = error / uncertainty
        score = np.sum(np.minimum(norm**2, 9.0)) + (delta[2] / 0.18)**2 + np.sum((delta[:2] / 1.5)**2)
        if score < best_score:
            best, best_inliers, best_score = candidate, norm <= 3.0, score
    if not np.any(best_inliers):
        return prior.copy(), 0
    a, b, weights = reference[best_inliers], current[best_inliers], weight[best_inliers]
    fit = rigid_fit(a, b, weights)
    if fit is not None and abs(wrap_angle(fit[2] - best[2])) < 0.18:
        return fit, len(a)
    # 单点不约束完整 SE(2)，只修正平移；远点修正权重更低。
    shift = np.average(a - b @ rotation(best[2]).T, axis=0, weights=weights)
    confidence = min(1.0, np.sum(weights) * 0.24)
    return np.r_[best[:2] + confidence * (shift - best[:2]), best[2]], len(a)


def triangulate(camera, pose_a, pixel_a, pose_b, pixel_b, *, min_angle=0.015):
    """求两条射线最近点的中点并检查基线、视差和正深度。"""
    origin_a, ray_a = camera.backproject_ray(pose_a, pixel_a)
    origin_b, ray_b = camera.backproject_ray(pose_b, pixel_b)
    ray_a /= np.linalg.norm(ray_a)
    ray_b /= np.linalg.norm(ray_b)
    if np.linalg.norm(origin_a - origin_b) < 0.15 or np.linalg.norm(np.cross(ray_a, ray_b)) < min_angle:
        return None
    distances = np.linalg.lstsq(np.column_stack((ray_a, -ray_b)), origin_b - origin_a, rcond=None)[0]
    if np.any(distances <= 0) or np.any(distances > 1.3 * camera.max_range_m):
        return None
    return 0.5 * (origin_a + distances[0] * ray_a + origin_b + distances[1] * ray_b)


def initialize_point(camera, samples):
    """先尝试最大基线三角化，再用高度交点中值降级。"""
    pose_a, uv_a = samples[0]
    pose_b, uv_b = max(samples, key=lambda item: np.linalg.norm(item[0][:2] - pose_a[:2]))
    point = triangulate(camera, pose_a, uv_a, pose_b, uv_b)
    if point is not None and abs(point[2] - camera.landmark_z) < 0.2:
        point[2] = camera.landmark_z
        projections = [camera.project(pose, point, require_visible=False) for pose, _ in samples]
        if all(p is not None for p in projections):
            errors = [np.linalg.norm(pixel - p[:2]) for (_, pixel), p in zip(samples, projections, strict=True)]
            if np.median(errors) <= max(3 * camera.sigma_px, 1.0):
                return point, "triangulation"
    points = [camera.backproject_plane(pose, pixel) for pose, pixel in samples]
    valid = [p for (pose, _), p in zip(samples, points, strict=True)
             if p is not None and np.linalg.norm(p[:2] - pose[:2]) <= 1.3 * camera.max_range_m]
    return (np.median(valid, axis=0), "height") if valid else (None, "invalid")
