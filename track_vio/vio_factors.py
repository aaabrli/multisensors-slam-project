"""二维紧耦合VIO使用的IMU与相机因子。"""
from __future__ import annotations

import numpy as np

from .preintegration import J2, PreintegratedImu, rotation2


STATE_DIM = 5  # [px, py, theta, vx, vy]


def sqrt_information(covariance, *, eigenvalue_floor: float = 1e-12) -> np.ndarray:
    """返回W，使W @ covariance @ W.T约等于单位阵。"""
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("协方差必须是方阵")
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    scale = max(float(np.max(np.abs(values))), 1.0)
    floor = max(float(eigenvalue_floor), np.finfo(float).eps * scale)
    values = np.maximum(values, floor)
    return np.diag(1.0 / np.sqrt(values)) @ vectors.T


def imu_factor(state_i, state_j, measurement: PreintegratedImu):
    """返回IMU残差及其对相邻两个5维状态的解析雅可比。

    残差顺序为起始机体系中的位置(2)、速度(2)、航向(1)。预积分量已按
    指定零偏计算，因此本函数对应“零偏已知”的第一层紧耦合。
    """
    state_i = np.asarray(state_i, dtype=float).reshape(-1)
    state_j = np.asarray(state_j, dtype=float).reshape(-1)
    if state_i.shape != (STATE_DIM,) or state_j.shape != (STATE_DIM,):
        raise ValueError("VIO状态必须是[px,py,theta,vx,vy]")
    p_i, p_j = state_i[:2], state_j[:2]
    v_i, v_j = state_i[3:5], state_j[3:5]
    theta_i, theta_j = float(state_i[2]), float(state_j[2])
    r_iw = rotation2(theta_i).T
    dt = float(measurement.dt)

    displacement = p_j - p_i - v_i * dt
    velocity_change = v_j - v_i
    residual = np.empty(5, dtype=float)
    residual[:2] = r_iw @ displacement - measurement.delta_p
    residual[2:4] = r_iw @ velocity_change - measurement.delta_v
    residual[4] = np.arctan2(
        np.sin(theta_j - theta_i - measurement.delta_theta),
        np.cos(theta_j - theta_i - measurement.delta_theta),
    )

    jac_i = np.zeros((5, STATE_DIM), dtype=float)
    jac_j = np.zeros((5, STATE_DIM), dtype=float)
    jac_i[:2, :2] = -r_iw
    jac_j[:2, :2] = r_iw
    jac_i[:2, 2] = -J2 @ r_iw @ displacement
    jac_i[:2, 3:5] = -r_iw * dt
    jac_i[2:4, 2] = -J2 @ r_iw @ velocity_change
    jac_i[2:4, 3:5] = -r_iw
    jac_j[2:4, 3:5] = r_iw
    jac_i[4, 2] = -1.0
    jac_j[4, 2] = 1.0
    return residual, jac_i, jac_j


def visual_factor(camera, state, point_xy, pixel):
    """返回像素重投影残差及其对VIO状态、定高地图点的雅可比。"""
    state = np.asarray(state, dtype=float).reshape(-1)
    point_xy = np.asarray(point_xy, dtype=float).reshape(-1)
    pixel = np.asarray(pixel, dtype=float).reshape(-1)
    if state.shape != (STATE_DIM,) or point_xy.shape != (2,) or pixel.shape != (2,):
        raise ValueError("视觉因子需要5维状态、二维地图点和二维像素")
    point = np.array([point_xy[0], point_xy[1], camera.landmark_z], dtype=float)
    residual = camera.residual(state[:3], point, pixel)
    jac_pose, jac_point3 = camera.jacobian(state[:3], point)
    jac_state = np.zeros((2, STATE_DIM), dtype=float)
    jac_state[:, :3] = jac_pose
    return residual, jac_state, jac_point3[:, :2]


def huber_block(residual, delta):
    """将二维白化残差映射为平方范数等于 2*Huber 的向量，并返回精确导数。"""
    if delta <= 0:
        raise ValueError("Huber 阈值必须为正")
    norm = np.linalg.norm(residual)
    if norm <= delta:
        return residual, np.eye(2)
    # 保留方向，长度变为 h(n)。径向导数 h'(n)，切向导数 h(n)/n。
    length = np.sqrt(delta * (2 * norm - delta))
    scale = length / norm
    unit = residual / norm
    derivative = scale * np.eye(2) + (delta / length - scale) * np.outer(unit, unit)
    return scale * residual, derivative


def numerical_jacobian(function, value, *, step: float = 1e-6) -> np.ndarray:
    """中心差分，仅用于单元测试和独立复核。"""
    value = np.asarray(value, dtype=float)
    base = np.asarray(function(value), dtype=float).reshape(-1)
    jacobian = np.empty((base.size, value.size), dtype=float)
    for index in range(value.size):
        delta = np.zeros_like(value)
        delta.flat[index] = step
        plus = np.asarray(function(value + delta), dtype=float).reshape(-1)
        minus = np.asarray(function(value - delta), dtype=float).reshape(-1)
        jacobian[:, index] = (plus - minus) / (2.0 * step)
    return jacobian
