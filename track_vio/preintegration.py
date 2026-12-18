"""面向当前二维仿真的 IMU 预积分。"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Sequence

import numpy as np

from .event_buffer import ImuSample


def rotation2(theta: float) -> np.ndarray:
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    return np.array([[c, -s], [s, c]], dtype=float)


J2 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)


@dataclass(frozen=True)
class ImuNoise:
    """离散测量噪声，以及可选的连续时间零偏随机游走。"""

    sigma_gyro: float
    sigma_accel: float
    sigma_gyro_bias_rw: float = 0.0
    sigma_accel_bias_rw: float = 0.0

    def __post_init__(self) -> None:
        values = (
            self.sigma_gyro,
            self.sigma_accel,
            self.sigma_gyro_bias_rw,
            self.sigma_accel_bias_rw,
        )
        if any(not np.isfinite(v) or v < 0.0 for v in values):
            raise ValueError("噪声标准差必须是有限非负数")


@dataclass(frozen=True)
class PreintegratedImu:
    """在起始机体系中表达的二维预积分结果。

    协方差的误差状态顺序为 ``[dp(2), dv(2), dtheta, dbg, dba(2)]``。
    """

    dt: float
    delta_p: np.ndarray
    delta_v: np.ndarray
    delta_theta: float
    covariance: np.ndarray
    n_samples: int

    def __post_init__(self) -> None:
        delta_p = np.asarray(self.delta_p, dtype=float).reshape(-1).copy()
        delta_v = np.asarray(self.delta_v, dtype=float).reshape(-1).copy()
        covariance = np.asarray(self.covariance, dtype=float).copy()
        if delta_p.shape != (2,) or delta_v.shape != (2,):
            raise ValueError("delta_p 和 delta_v 必须是二维向量")
        if covariance.shape != (8, 8):
            raise ValueError("预积分协方差必须是 8×8")
        object.__setattr__(self, "delta_p", delta_p)
        object.__setattr__(self, "delta_v", delta_v)
        object.__setattr__(self, "covariance", covariance)


def preintegrate(
    samples: Sequence[ImuSample],
    *,
    start_time: float,
    end_time: float | None = None,
    gyro_bias: float = 0.0,
    accel_bias=(0.0, 0.0),
    noise: ImuNoise | None = None,
) -> PreintegratedImu:
    """把 ``(start_time, end_time]`` 内的 IMU 压缩为一个相对运动约束。

    IMU 时间戳位于采样小区间右端。只积分机体系 x/y 比力和 z 轴
    角速度；z 轴比力中的重力不进入二维运动。
    """
    if not samples:
        raise ValueError("预积分至少需要一条 IMU")
    accel_bias = np.asarray(accel_bias, dtype=float).reshape(-1)
    if accel_bias.shape != (2,):
        raise ValueError("accel_bias 必须是二维向量")
    if not np.isfinite(gyro_bias) or not np.all(np.isfinite(accel_bias)):
        raise ValueError("零偏必须是有限数")
    noise = noise or ImuNoise(0.0, 0.0)

    delta_p = np.zeros(2, dtype=float)
    delta_v = np.zeros(2, dtype=float)
    delta_theta = 0.0
    covariance = np.zeros((8, 8), dtype=float)
    previous_t = float(start_time)

    q = np.diag(
        [
            noise.sigma_accel**2,
            noise.sigma_accel**2,
            noise.sigma_gyro**2,
            noise.sigma_gyro_bias_rw**2,
            noise.sigma_accel_bias_rw**2,
            noise.sigma_accel_bias_rw**2,
        ]
    )

    for sample in samples:
        dt = float(sample.t - previous_t)
        if dt <= 0.0:
            raise ValueError("IMU 时间必须严格递增且晚于 start_time")
        omega = float(sample.gyro[2] - gyro_bias)
        accel = sample.accel[:2] - accel_bias
        theta_mid = delta_theta + 0.5 * omega * dt
        r_mid = rotation2(theta_mid)
        accel_start = r_mid @ accel

        # 中点姿态配合常加速度更新；结果始终在区间起始机体系表达。
        delta_p = delta_p + delta_v * dt + 0.5 * accel_start * dt * dt
        delta_v = delta_v + accel_start * dt
        delta_theta = delta_theta + omega * dt

        # 一阶误差传播，状态顺序 [p, v, theta, bg, ba]。
        f = np.eye(8, dtype=float)
        da_dtheta = r_mid @ J2 @ accel
        da_dbg = -0.5 * da_dtheta * dt
        f[0:2, 2:4] = np.eye(2) * dt
        f[0:2, 4] = 0.5 * da_dtheta * dt * dt
        f[0:2, 5] = 0.5 * da_dbg * dt * dt
        f[0:2, 6:8] = -0.5 * r_mid * dt * dt
        f[2:4, 4] = da_dtheta * dt
        f[2:4, 5] = da_dbg * dt
        f[2:4, 6:8] = -r_mid * dt
        f[4, 5] = -dt

        g = np.zeros((8, 6), dtype=float)
        g[0:2, 0:2] = 0.5 * r_mid * dt * dt
        g[2:4, 0:2] = r_mid * dt
        g[4, 2] = dt
        # 零偏随机游走标准差按每 sqrt(s) 给出。
        g[5, 3] = sqrt(dt)
        g[6:8, 4:6] = np.eye(2) * sqrt(dt)
        covariance = f @ covariance @ f.T + g @ q @ g.T
        covariance = 0.5 * (covariance + covariance.T)
        previous_t = float(sample.t)

    if end_time is not None and abs(previous_t - float(end_time)) > 1e-9:
        raise ValueError(
            f"最后一条 IMU 位于 {previous_t:.9f}，没有覆盖区间右端 {float(end_time):.9f}"
        )
    return PreintegratedImu(
        dt=previous_t - float(start_time),
        delta_p=delta_p,
        delta_v=delta_v,
        delta_theta=delta_theta,
        covariance=covariance,
        n_samples=len(samples),
    )
