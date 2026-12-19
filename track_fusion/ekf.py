"""可开关的多传感器融合 EKF-SLAM。

预测有两条路：IMU 预积分（状态含速度，与 `track_vio.preintegration` 的误差状态同序）
或轮速弧推进。更新有四种：激光距离方位、相机像素、轮速纵向速度。
路标按仿真给出的真值 id 分配固定下标，不做数据关联——关联的难点由 A 线的 E2 专门考察，
本线只回答「把传感器放进同一组状态里各自值多少」。

约简约定（写进 README 与报告）：
1. 状态顺序 ``[px, py, vx, vy, theta]`` 加每个路标两个自由度；航向始终折到 ``(-pi, pi]``。
2. IMU 开时由 IMU 驱动预测，轮速只提供纵向速度观测（角速度由陀螺负责）；
   IMU 关时由轮速的 ``(delta_s, delta_theta)`` 驱动预测，速度直接由读数设定。
3. 观测一律按马氏距离门限拒绝（``gate=25``，二维 95% 是 5.99）。
"""

from __future__ import annotations

import numpy as np

from slam_platform.conventions import wrap_angle
from slam_platform.spec import CAMERA, LANDMARK_Z

from .models import (J2, THETA_INDEX, body_velocity, pixel_model, pose_from_state,
                     propagate_arc, range_bearing_model, rotation, wheel_longitudinal_model)

STATE_DIM = 5


class FusionEkf:
    """带路标状态的多传感器 EKF。"""

    def __init__(self, init_pose, landmark_ids, *, landmark_z: float = LANDMARK_Z,
                 camera=CAMERA, sigma_range: float = 0.05, sigma_bearing: float = 0.01,
                 sigma_pixel: float = 1.0, sigma_wheel_trans: float = 0.005,
                 sigma_wheel_rot: float = 0.002, imu_noise=None,
                 gyro_bias: float = 0.0, accel_bias=(0.0, 0.0),
                 init_xy_sigma: float = 0.02, init_theta_sigma: float = 0.01,
                 init_velocity_sigma: float = 1.0, landmark_sigma: float = 1.0,
                 initial_speed: float = 0.0, gate: float = 25.0):
        self.landmark_z = float(landmark_z)
        self.camera = camera
        self.sigma_range = float(sigma_range)
        self.sigma_bearing = float(sigma_bearing)
        self.sigma_pixel = float(sigma_pixel)
        self.sigma_wheel_trans = float(sigma_wheel_trans)
        self.sigma_wheel_rot = float(sigma_wheel_rot)
        self.imu_noise = imu_noise
        self.gyro_bias = float(gyro_bias)
        self.accel_bias = (float(accel_bias[0]), float(accel_bias[1]))
        self.landmark_sigma = float(landmark_sigma)
        self.gate = float(gate)

        pose = np.asarray(init_pose, dtype=float).reshape(3)
        self._slots = {int(landmark_id): index for index, landmark_id in enumerate(landmark_ids)}
        self.x = np.zeros(STATE_DIM + 2 * len(self._slots), dtype=float)
        self.x[0:2] = pose[0:2]
        self.x[THETA_INDEX] = wrap_angle(float(pose[2]))
        self.x[2:4] = float(initial_speed) * np.array([np.cos(self.x[THETA_INDEX]),
                                                       np.sin(self.x[THETA_INDEX])])
        self.P = np.zeros((self.x.size, self.x.size), dtype=float)
        self.P[0, 0] = self.P[1, 1] = float(init_xy_sigma) ** 2
        self.P[2, 2] = self.P[3, 3] = float(init_velocity_sigma) ** 2
        self.P[THETA_INDEX, THETA_INDEX] = float(init_theta_sigma) ** 2
        for index in range(len(self._slots)):
            block = slice(STATE_DIM + 2 * index, STATE_DIM + 2 * index + 2)
            self.P[block, block] = np.eye(2) * float(landmark_sigma) ** 2
        self.initialized: set[int] = set()
        self.updates_accepted = 0
        self.updates_rejected = 0

    # ---- 基本读取 -------------------------------------------------------
    @property
    def pose(self) -> np.ndarray:
        return pose_from_state(self.x)

    @property
    def velocity(self) -> np.ndarray:
        """世界系速度。"""
        return self.x[2:4].copy()

    @property
    def landmark_count(self) -> int:
        return len(self._slots)

    def landmark_xy(self, landmark_id):
        slot = self._slot(landmark_id)
        return self.x[STATE_DIM + 2 * slot: STATE_DIM + 2 * slot + 2].copy()

    def landmark_sigma_xy(self, landmark_id) -> float:
        slot = self._slot(landmark_id)
        block = slice(STATE_DIM + 2 * slot, STATE_DIM + 2 * slot + 2)
        return float(np.sqrt(np.trace(self.P[block, block]) / 2.0))

    def _slot(self, landmark_id) -> int:
        try:
            return self._slots[int(landmark_id)]
        except KeyError as error:
            raise KeyError(f"没有为路标 {landmark_id} 分配状态下标") from error

    # ---- 内部工具 -------------------------------------------------------
    def _expand(self, jacobian, slot, dim):
        """把 ``(dim, 7)`` 的模型雅可比拼成整条状态维度的雅可比。"""
        full = np.zeros((dim, self.x.size), dtype=float)
        full[:, 0:STATE_DIM] = jacobian[:, 0:STATE_DIM]
        if slot is not None:
            block = slice(STATE_DIM + 2 * slot, STATE_DIM + 2 * slot + 2)
            full[:, block] = jacobian[:, STATE_DIM:STATE_DIM + 2]
        return full

    def _apply(self, residual, full_jacobian, covariance):
        """一次 EKF 更新：Joseph 形式并复核马氏门限。"""
        residual = np.asarray(residual, dtype=float).reshape(-1)
        innovation = full_jacobian @ self.P @ full_jacobian.T + covariance
        try:
            distance = float(residual @ np.linalg.solve(innovation, residual))
            gain = self.P @ full_jacobian.T @ np.linalg.inv(innovation)
        except np.linalg.LinAlgError:
            self.updates_rejected += 1
            return False, float("inf")
        if distance > self.gate:
            self.updates_rejected += 1
            return False, distance
        self.x = self.x + gain @ residual
        identity = np.eye(self.x.size)
        form = identity - gain @ full_jacobian
        self.P = form @ self.P @ form.T + gain @ covariance @ gain.T
        self.P = 0.5 * (self.P + self.P.T)
        self.x[THETA_INDEX] = wrap_angle(self.x[THETA_INDEX])
        self.updates_accepted += 1
        return True, distance

    def _add_noise(self, jacobian, covariance):
        self.P = jacobian @ self.P @ jacobian.T + covariance
        self.P = 0.5 * (self.P + self.P.T)

    # ---- 预测 -----------------------------------------------------------
    def predict_inertial(self, samples, *, start_time, end_time):
        """用一段 IMU 预积分推进状态，过程噪声取预积分协方差的前 5×5 块。"""
        if self.imu_noise is None:
            raise ValueError("没有配置 IMU 噪声参数")
        from track_vio.preintegration import preintegrate

        pim = preintegrate(samples, start_time=start_time, end_time=end_time,
                           gyro_bias=self.gyro_bias, accel_bias=self.accel_bias,
                           noise=self.imu_noise)
        theta = float(self.x[THETA_INDEX])
        rotate = rotation(theta)
        self.x[0:2] = self.x[0:2] + self.x[2:4] * pim.dt + rotate @ pim.delta_p
        self.x[2:4] = self.x[2:4] + rotate @ pim.delta_v
        self.x[THETA_INDEX] = wrap_angle(theta + float(pim.delta_theta))

        jacobian = np.eye(self.x.size)
        jacobian[0:2, 2:4] = np.eye(2) * pim.dt
        jacobian[0:2, THETA_INDEX] = rotate @ J2 @ np.asarray(pim.delta_p)
        jacobian[2:4, THETA_INDEX] = rotate @ J2 @ np.asarray(pim.delta_v)
        process = np.zeros((self.x.size, self.x.size))
        process[0:STATE_DIM, 0:STATE_DIM] = np.asarray(pim.covariance)[0:STATE_DIM, 0:STATE_DIM]
        self._add_noise(jacobian, process)
        return pim

    def predict_wheel(self, delta_s: float, delta_theta: float, dt: float):
        """轮速增量驱动预测：位姿按精确弧推进，速度由读数设定。

        协方差用「弦向量」的一阶展开：位移对 (delta_s, delta_theta, theta) 的导数取
        ``d(chord)/d(delta_s) = [cos, sin]``、``d(chord)/d(delta_theta) = ds/2·[-sin, cos]``、
        ``d(chord)/d(theta) = ds·[-sin, cos]``（theta_mid = theta + delta_theta/2）。
        """
        if dt <= 0.0:
            raise ValueError("轮速区间长度必须为正")
        before = self.pose
        after = propagate_arc(before, delta_s, delta_theta)
        theta_mid = float(before[2]) + 0.5 * float(delta_theta)
        direction = np.array([np.cos(theta_mid), np.sin(theta_mid)])
        perpendicular = np.array([-np.sin(theta_mid), np.cos(theta_mid)])

        jacobian = np.eye(self.x.size)
        jacobian[0:2, THETA_INDEX] = float(delta_s) * perpendicular
        self.x[0:2] = after[0:2]
        self.x[THETA_INDEX] = wrap_angle(float(after[2]))
        self.x[2:4] = float(delta_s) / dt * rotation(wrap_angle(float(after[2]))) @ np.array([1.0, 0.0])

        speed = float(delta_s) / dt
        jacobian[2:4, THETA_INDEX] = speed * perpendicular
        # 输入噪声 (delta_s, delta_theta) 到状态的映射；由此得到的协方差天然半正定。
        # 以前手写的「速度-航向交叉项」取的是速度方差（0.25），远大于 sqrt(P_theta*P_v)，
        # 让 P 失去正定，激光更新的马氏距离失控，17585/18057 条更新被门限拒掉。
        mapping = np.zeros((self.x.size, 2))
        mapping[0:2, 0] = direction
        mapping[0:2, 1] = 0.5 * float(delta_s) * perpendicular
        mapping[2:4, 0] = direction / dt
        mapping[2:4, 1] = 0.5 * speed * perpendicular
        mapping[THETA_INDEX, 1] = 1.0
        process = mapping @ np.diag([self.sigma_wheel_trans ** 2,
                                     self.sigma_wheel_rot ** 2]) @ mapping.T
        self._add_noise(jacobian, process)
        return after

    # ---- 更新 -----------------------------------------------------------
    def initialize_landmark(self, landmark_id, point, *, sigma: float | None = None):
        """给路标一个初始位置与初始协方差（由调用方按读数算出）。"""
        slot = self._slot(landmark_id)
        block = slice(STATE_DIM + 2 * slot, STATE_DIM + 2 * slot + 2)
        self.x[block] = np.asarray(point, dtype=float).reshape(2)
        self.P[block, block] = np.eye(2) * float(sigma if sigma is not None else self.landmark_sigma) ** 2
        self.initialized.add(int(landmark_id))

    def update_range_bearing(self, landmark_id, measurement):
        slot = self._slot(landmark_id)
        predicted, jacobian = range_bearing_model(self.x, self.landmark_xy(landmark_id))
        residual = np.array([float(measurement[0]) - predicted[0],
                             wrap_angle(float(measurement[1]) - predicted[1])])
        covariance = np.diag([self.sigma_range ** 2, self.sigma_bearing ** 2])
        return self._apply(residual, self._expand(jacobian, slot, 2), covariance)

    def update_pixel(self, landmark_id, measurement):
        slot = self._slot(landmark_id)
        predicted, jacobian = pixel_model(self.x, self.landmark_xy(landmark_id),
                                          landmark_z=self.landmark_z, camera=self.camera)
        if predicted is None:
            return None, None
        residual = np.array([float(measurement[0]) - predicted[0],
                             float(measurement[1]) - predicted[1]])
        covariance = np.eye(2) * self.sigma_pixel ** 2
        return self._apply(residual, self._expand(jacobian, slot, 2), covariance)

    def update_wheel_speed(self, delta_s: float, dt: float):
        """轮速纵向速度观测（IMU 负责角速度时用这一条）。"""
        measured = float(delta_s) / dt
        predicted, jacobian = wheel_longitudinal_model(self.x)
        full = np.zeros((1, self.x.size), dtype=float)
        full[0, 0:STATE_DIM] = jacobian
        covariance = np.array([[self.sigma_wheel_trans ** 2 / dt ** 2]])
        return self._apply(np.array([measured - predicted]), full, covariance)

    def lateral_speed(self) -> float:
        """机体系横向速度，用来检查轮速模型「无侧滑」的假设。"""
        return float(body_velocity(self.x)[1])
