"""多传感器融合用的观测模型与传播片段：激光距离方位、相机像素、轮速读数。

状态顺序与 `track_vio.preintegration` 的误差状态一致：``[px, py, vx, vy, theta]``，
路标块接在后面，每个路标两个自由度。观测雅可比一律返回 ``(2, 7)``：
前 5 列对应状态块，后 2 列对应该路标块，由滤波器按路标下标拼进整条雅可比。
"""

from __future__ import annotations

import numpy as np

from slam_platform.conventions import wrap_angle
from slam_platform.sensors import project_pixel as platform_project_pixel
from slam_platform.spec import CAMERA, LANDMARK_Z

STATE_DIM = 5
THETA_INDEX = 4
J2 = np.array([[0.0, -1.0], [1.0, 0.0]])


def rotation(theta: float) -> np.ndarray:
    """世界系相对于机体系的二维旋转。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


def pose_from_state(state) -> np.ndarray:
    """取 ``[x, y, theta]``，航向折到 ``(-pi, pi]``。"""
    values = np.asarray(state, dtype=float).reshape(-1)
    return np.array([values[0], values[1], wrap_angle(values[THETA_INDEX])], dtype=float)


def body_velocity(state) -> np.ndarray:
    """把世界系状态速度旋到机体系。"""
    values = np.asarray(state, dtype=float).reshape(-1)
    return rotation(values[THETA_INDEX]).T @ values[2:4]


def world_velocity(state) -> np.ndarray:
    """世界系速度：状态里的第 2、3 个分量本身就是世界系速度。"""
    values = np.asarray(state, dtype=float).reshape(-1)
    return values[2:4].copy()


def range_bearing_model(state, landmark) -> tuple[np.ndarray, np.ndarray]:
    """距离方位观测：``h = (range, bearing)``，bearing 已折到 ``(-pi, pi]``。"""
    values = np.asarray(state, dtype=float).reshape(-1)
    point = np.asarray(landmark, dtype=float).reshape(2)
    dx = float(point[0] - values[0])
    dy = float(point[1] - values[1])
    distance = float(np.hypot(dx, dy))
    if distance < 1e-9:
        raise ValueError("路标与机体重合，距离方位不可定义")
    bearing = wrap_angle(np.arctan2(dy, dx) - float(values[THETA_INDEX]))
    jacobian = np.zeros((2, 7))
    # h = [r, bearing] 对位置的导数：d r/d p = -(p - l)/r，d bearing/d p = [dy, -dx]/r^2。
    # 这里曾经整体少了一个负号，更新会把状态往反方向推，新息越推越大，最后全被门限拒掉。
    jacobian[:, 0:2] = np.array([[-dx / distance, -dy / distance],
                                 [dy / (distance ** 2), -dx / (distance ** 2)]])
    jacobian[1, THETA_INDEX] = -1.0
    jacobian[:, 5:7] = -jacobian[:, 0:2]
    return np.array([distance, bearing]), jacobian


def pixel_model(state, landmark, *, landmark_z: float = LANDMARK_Z,
                camera=CAMERA, step_xy: float = 1e-4, step_theta: float = 1e-6
                ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """相机像素观测：``h = (u, v)``，看不见时返回 ``(None, None)``。

    雅可比用中心差分。像素对路标世界位置的解析式在掠射角附近不稳，
    数值步长取 1e-4 m（位置）与 1e-6 rad（航向），由 tests 与平台投影对账。
    """
    values = np.asarray(state, dtype=float).reshape(-1)
    point = np.asarray(landmark, dtype=float).reshape(2)
    projected = platform_project_pixel(pose_from_state(values), point, landmark_z, camera)
    if projected is None:
        return None, None
    jacobian = np.zeros((2, 7))
    # 位姿三列扰动状态本身；路标两列扰动路标点 —— 状态只有 5 维，直接扰动下标 5、6 会越界。
    for index, step in ((0, step_xy), (1, step_xy), (THETA_INDEX, step_theta)):
        plus = values.copy()
        minus = values.copy()
        plus[index] += step
        minus[index] -= step
        up = platform_project_pixel(pose_from_state(plus), point, landmark_z, camera)
        um = platform_project_pixel(pose_from_state(minus), point, landmark_z, camera)
        if up is None or um is None:
            return None, None
        jacobian[:, index] = (np.asarray(up[:2], dtype=float)
                              - np.asarray(um[:2], dtype=float)) / (2.0 * step)
    for offset, column in ((0, 5), (1, 6)):
        delta = np.zeros(2)
        delta[offset] = step_xy
        up = platform_project_pixel(pose_from_state(values), point + delta, landmark_z, camera)
        um = platform_project_pixel(pose_from_state(values), point - delta, landmark_z, camera)
        if up is None or um is None:
            return None, None
        jacobian[:, column] = (np.asarray(up[:2], dtype=float)
                               - np.asarray(um[:2], dtype=float)) / (2.0 * step_xy)
    return np.array([float(projected[0]), float(projected[1])]), jacobian


def wheel_longitudinal_model(state) -> tuple[float, np.ndarray]:
    """轮速读数的纵向分量：机体系前向速度，雅可比长度 5。"""
    values = np.asarray(state, dtype=float).reshape(-1)
    theta = float(values[THETA_INDEX])
    c, s = np.cos(theta), np.sin(theta)
    measured = c * values[2] + s * values[3]
    jacobian = np.zeros(STATE_DIM)
    jacobian[2] = c
    jacobian[3] = s
    jacobian[THETA_INDEX] = -s * values[2] + c * values[3]
    return float(measured), jacobian


def propagate_arc(pose, delta_s: float, delta_theta: float) -> np.ndarray:
    """恒定角速度的精确弧推进，与 ``slam_platform.conventions.advance_raw`` 同口径。"""
    state = np.asarray(pose, dtype=float).reshape(3).copy()
    omega = float(delta_theta)
    if abs(omega) < 1e-12:
        return np.array([state[0] + delta_s * np.cos(state[2]),
                         state[1] + delta_s * np.sin(state[2]),
                         wrap_angle(state[2])], dtype=float)
    radius = float(delta_s) / omega
    theta_end = state[2] + omega
    return np.array([state[0] + radius * (np.sin(theta_end) - np.sin(state[2])),
                     state[1] - radius * (np.cos(theta_end) - np.cos(state[2])),
                     wrap_angle(theta_end)], dtype=float)
