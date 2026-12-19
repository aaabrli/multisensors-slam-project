"""四个传感器的无噪声模型和带噪声采样。

每个传感器使用自己的随机子流。关掉相机不会改变轮速、激光或 IMU 的数值。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conventions import wrap_angle, yaw_rotation
from .spec import (
    ASSOC_CLUTTER,
    ASSOC_NONE,
    CAMERA,
    DT,
    IMU,
    LANDMARK_Z,
    LIDAR,
    R_BC,
    SENSOR_RANK,
    STREAM_ID,
    WHEEL,
    ticks_per_sample,
)
from .world import GroundTruth


@dataclass
class EventDraft:
    t: float
    sensor: str
    z: np.ndarray
    assoc: int
    ordinal: int


def range_bearing(pose, landmark_xy) -> tuple[float, float]:
    """机体坐标系下的距离和方位。方位已折到 (-pi, pi]，正值在机体左侧。"""
    dx = float(landmark_xy[0]) - float(pose[0])
    dy = float(landmark_xy[1]) - float(pose[1])
    return float(np.hypot(dx, dy)), wrap_angle(np.arctan2(dy, dx) - float(pose[2]))


def _camera_arrays(camera=CAMERA):
    t_bc = np.asarray(camera.t_bc, dtype=float)
    return R_BC, t_bc


def project_pixel(pose, landmark_xy, landmark_z: float = LANDMARK_Z, camera=CAMERA):
    """把路标投到像素。看不见（在相机后面、超出量程或落在画面外）时返回 None。

    返回 (u, v, z_c)，z_c 是相机坐标系下的深度（米）。
    """
    point_w = np.array(
        [float(landmark_xy[0]), float(landmark_xy[1]), float(landmark_z)],
        dtype=float,
    )
    t_wb = np.array([float(pose[0]), float(pose[1]), 0.0], dtype=float)
    p_b = yaw_rotation(float(pose[2])).T @ (point_w - t_wb)
    r_bc, t_bc = _camera_arrays(camera)
    p_c = r_bc.T @ (p_b - t_bc)
    z_c = float(p_c[2])
    if z_c <= 1e-6:
        return None
    if float(np.linalg.norm(p_c)) > camera.max_range:
        return None
    u = camera.fx * float(p_c[0]) / z_c + camera.cx
    v = camera.fy * float(p_c[1]) / z_c + camera.cy
    if not (0.0 <= u < camera.width and 0.0 <= v < camera.height):
        return None
    return float(u), float(v), z_c


def backproject_pixel(pose, u: float, v: float, landmark_z: float = LANDMARK_Z, camera=CAMERA):
    """已知路标高度时，把像素反投回世界系 xy。射线与水平面平行时返回 None。"""
    denom = float(v) - camera.cy
    if abs(denom) < 1e-12:
        return None
    z_c = (float(camera.t_bc[2]) - float(landmark_z)) * camera.fy / denom
    if z_c <= 1e-6:
        return None
    p_c = z_c * np.array(
        [(float(u) - camera.cx) / camera.fx,
         (float(v) - camera.cy) / camera.fy,
         1.0],
        dtype=float,
    )
    r_bc, t_bc = _camera_arrays(camera)
    p_b = r_bc @ p_c + t_bc
    t_wb = np.array([float(pose[0]), float(pose[1]), 0.0], dtype=float)
    p_w = yaw_rotation(float(pose[2])) @ p_b + t_wb
    return p_w[:2].copy()


def _rng(sensor_key: str, seed: int) -> np.random.Generator:
    ss = np.random.SeedSequence([STREAM_ID[sensor_key], int(seed)])
    return np.random.default_rng(ss)


def _finish(drafts: list[EventDraft]) -> tuple[list[tuple[float, str, np.ndarray]], np.ndarray]:
    drafts.sort(key=lambda d: (d.t, SENSOR_RANK[d.sensor], d.ordinal))
    events = []
    assoc = np.empty(len(drafts), dtype=np.int32)
    for i, d in enumerate(drafts):
        events.append((float(d.t), d.sensor, np.asarray(d.z, dtype=float).copy()))
        assoc[i] = int(d.assoc)
    return events, assoc


def sample_sensors(
    gt: GroundTruth,
    landmarks: np.ndarray,
    seed: int,
    sensors: tuple[str, ...],
    noise: bool,
) -> tuple[list[tuple[float, str, np.ndarray]], np.ndarray]:
    """按时间生成事件。返回 (events, assoc_ids)，两者行号对齐。"""
    selected = set(sensors)
    unknown = selected - set(SENSOR_RANK)
    if unknown:
        raise ValueError(f"未知传感器: {sorted(unknown)}")

    drafts: list[EventDraft] = []
    ordinal = 0
    n = gt.times.shape[0] - 1

    if "imu" in selected:
        drafts.extend(_sample_imu(gt, n, seed, noise, ordinal))
        ordinal += n
    if "wheel_odom" in selected:
        wheel, ordinal = _sample_wheel(gt, n, seed, noise, ordinal)
        drafts.extend(wheel)
    if "lidar_rb" in selected:
        lidar, ordinal = _sample_lidar(gt, landmarks, n, seed, noise, ordinal)
        drafts.extend(lidar)
    if "cam_px" in selected:
        cam, ordinal = _sample_camera(gt, landmarks, n, seed, noise, ordinal)
        drafts.extend(cam)

    return _finish(drafts)


def _sample_imu(gt: GroundTruth, n: int, seed: int, noise: bool, ordinal0: int) -> list[EventDraft]:
    rng = _rng("imu", seed)
    step = ticks_per_sample(IMU.rate_hz)
    out: list[EventDraft] = []
    for k in range(step, n + 1, step):
        omega = float(gt.w_step[k])
        v = float(gt.v_step[k])
        # 比力 = 加速度 - 重力在机体系的分量。水平静止时 az = +g。
        # 纵向比力是这一拍相对上一拍的线速度变化。v_step[0] 只是占位 0，
        # 第一拍没有上一拍，不能拿它当“从静止加速”。匀速段因此仍是 ax = 0。
        if k > step:
            longitudinal = (v - float(gt.v_step[k - step])) / (step * DT)
        else:
            longitudinal = 0.0
        specific = np.array([longitudinal, v * omega, IMU.g], dtype=float)
        gyro = np.array([0.0, 0.0, omega], dtype=float)
        if noise:
            gyro = gyro + rng.normal(0.0, IMU.sigma_gyro, size=3)
            specific = specific + rng.normal(0.0, IMU.sigma_acc, size=3)
        z = np.concatenate([gyro, specific])
        out.append(EventDraft(float(gt.times[k]), "imu", z, ASSOC_NONE, ordinal0 + k))
    return out


def _sample_wheel(gt: GroundTruth, n: int, seed: int, noise: bool, ordinal0: int):
    rng = _rng("wheel_odom", seed)
    step = ticks_per_sample(WHEEL.rate_hz)
    out: list[EventDraft] = []
    for k in range(step, n + 1, step):
        # 这一窗里的角速度是常数（段长是 step 的整数倍）。
        ds = float(np.sum(gt.v_step[k - step + 1: k + 1]) * DT)
        dth = float(np.sum(gt.w_step[k - step + 1: k + 1]) * DT)
        z = np.array([ds, dth], dtype=float)
        if noise:
            z[0] += float(rng.normal(0.0, WHEEL.sigma_trans))
            z[1] += float(rng.normal(0.0, WHEEL.sigma_rot))
        z[1] = wrap_angle(z[1])
        out.append(EventDraft(float(gt.times[k]), "wheel_odom", z, ASSOC_NONE, ordinal0 + k))
    return out, ordinal0 + n


def _sample_lidar(gt, landmarks, n, seed, noise, ordinal0):
    rng_meas = _rng("lidar_rb", seed)
    rng_clutter = _rng("lidar_clutter", seed)
    step = ticks_per_sample(LIDAR.rate_hz)
    out: list[EventDraft] = []
    serial = 0
    for k in range(step, n + 1, step):
        pose = gt.poses[k]
        visible: list[tuple[int, float, float]] = []
        for lid in range(landmarks.shape[0]):
            r, b = range_bearing(pose, landmarks[lid])
            if LIDAR.min_range <= r <= LIDAR.max_range:
                visible.append((lid, r, b))
        if noise and visible:
            noise_rb = rng_meas.normal(0.0, 1.0, size=(len(visible), 2))
        else:
            noise_rb = None
        for j, (lid, r, b) in enumerate(visible):
            z = np.array([r, b], dtype=float)
            if noise_rb is not None:
                z[0] += noise_rb[j, 0] * LIDAR.sigma_range
                z[1] = wrap_angle(z[1] + noise_rb[j, 1] * LIDAR.sigma_bearing)
            out.append(EventDraft(float(gt.times[k]), "lidar_rb", z, lid, ordinal0 + serial))
            serial += 1
        if noise and float(rng_clutter.random()) < LIDAR.clutter_prob:
            zr = float(rng_clutter.uniform(LIDAR.min_range, LIDAR.max_range))
            zb = wrap_angle(float(rng_clutter.uniform(-np.pi, np.pi)))
            z = np.array([zr, zb], dtype=float)
            out.append(EventDraft(float(gt.times[k]), "lidar_rb", z, ASSOC_CLUTTER, ordinal0 + serial))
            serial += 1
    return out, ordinal0 + serial + 1


def _sample_camera(gt, landmarks, n, seed, noise, ordinal0):
    rng = _rng("cam_px", seed)
    step = ticks_per_sample(CAMERA.rate_hz)
    out: list[EventDraft] = []
    serial = 0
    for k in range(step, n + 1, step):
        pose = gt.poses[k]
        visible = []
        for lid in range(landmarks.shape[0]):
            pix = project_pixel(pose, landmarks[lid])
            if pix is not None:
                visible.append((lid, pix[0], pix[1]))
        if noise and visible:
            noise_px = rng.normal(0.0, CAMERA.sigma_px, size=(len(visible), 2))
        else:
            noise_px = None
        for j, (lid, u, v) in enumerate(visible):
            z = np.array([u, v], dtype=float)
            if noise_px is not None:
                z += noise_px[j]
            out.append(EventDraft(float(gt.times[k]), "cam_px", z, lid, ordinal0 + serial))
            serial += 1
    return out, ordinal0 + serial + 1
