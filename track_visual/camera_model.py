"""读取标定并实现平面机体上的针孔相机几何。"""

from dataclasses import dataclass

import numpy as np


_MIN_DEPTH = 1e-6  # 与平台的深度判据一致，单位为米。


def depth_sigma_per_m2(meta):
    """从 meta 的测深传感器描述推标准差系数；没有就返回 None。

    伪立体给出的是视差噪声，深度噪声按经典放大 σ_z = z²·σ_d/(f·B) 折算，
    与生成端 `depth_noise_sigma` 用的是同一个公式。
    """
    spec = meta.get("depth_sensor")
    if not spec:
        return None
    focal = float(spec["focal_px"])
    baseline = float(spec["baseline_m"])
    if focal <= 0 or baseline <= 0:
        return None
    return float(spec["sigma_disparity_px"]) / (focal * baseline)


@dataclass(frozen=True, eq=False)
class CameraModel:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    rate_hz: float
    max_range_m: float
    sigma_px: float
    R_bc: np.ndarray
    t_bc: np.ndarray
    landmark_z: float
    depth_sigma_per_m2: float | None = None  # 测深标准差系数，σ_z = 系数 × z²

    @classmethod
    def from_meta(cls, meta):
        """R_bc 的列是相机坐标轴在机体系下的方向。"""
        camera = meta["camera"]
        return cls(
            fx=float(camera["fx"]), fy=float(camera["fy"]),
            cx=float(camera["cx"]), cy=float(camera["cy"]),
            width=int(camera["width"]), height=int(camera["height"]),
            rate_hz=float(camera["rate_hz"]), max_range_m=float(camera["max_range_m"]),
            sigma_px=float(camera["sigma_px"]),
            R_bc=np.array(camera["R_bc"], dtype=float),
            t_bc=np.array(camera["t_bc_m"], dtype=float),
            landmark_z=float(meta["landmark_z_m"]),
            depth_sigma_per_m2=depth_sigma_per_m2(meta),
        )

    @staticmethod
    def _body_pose(pose):
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([x, y, 0.0])

    def world_to_body(self, pose, point):
        R_wb, t_wb = self._body_pose(pose)
        return R_wb.T @ (point - t_wb)

    def body_to_world(self, pose, point):
        R_wb, t_wb = self._body_pose(pose)
        return R_wb @ point + t_wb

    def body_to_camera(self, point):
        return self.R_bc.T @ (point - self.t_bc)

    def camera_to_body(self, point):
        return self.R_bc @ point + self.t_bc

    def world_to_camera(self, pose, point):
        return self.body_to_camera(self.world_to_body(pose, point))

    def camera_to_world(self, pose, point):
        return self.body_to_world(pose, self.camera_to_body(point))

    def _pixel(self, point_c):
        x, y, z = point_c
        return np.array([self.fx * x / z + self.cx, self.fy * y / z + self.cy])

    def project(self, pose, point, *, require_visible=True):
        """返回 [u, v, 深度]。默认按平台的正深度、量程和画幅过滤。"""
        point_c = self.world_to_camera(pose, point)
        if not np.all(np.isfinite(point_c)) or point_c[2] <= _MIN_DEPTH:
            return None
        pixel = self._pixel(point_c)
        if require_visible and (
            np.linalg.norm(point_c) > self.max_range_m
            or not (0 <= pixel[0] < self.width and 0 <= pixel[1] < self.height)
        ):
            return None
        return np.r_[pixel, point_c[2]]

    def pixel_to_camera_ray(self, pixel, *, unit=False):
        """返回相机系射线。VIO 可请求单位向量，再用自己的 SE(3) 位姿。"""
        u, v = pixel
        ray = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        return ray / np.linalg.norm(ray) if unit else ray

    def pixel_covariance(self):
        """返回由标定给出的名义像素测量协方差。"""
        return np.eye(2) * self.sigma_px**2

    def backproject_ray(self, pose, pixel):
        """返回世界系中的相机光心和射线方向，射线参数等于相机系深度。"""
        R_wb, t_wb = self._body_pose(pose)
        ray_c = self.pixel_to_camera_ray(pixel)
        return R_wb @ self.t_bc + t_wb, R_wb @ self.R_bc @ ray_c

    def backproject_plane(self, pose, pixel):
        """返回射线与已知高度平面的世界系三维交点。"""
        origin, ray = self.backproject_ray(pose, pixel)
        if not np.all(np.isfinite(ray)) or abs(ray[2]) < 1e-12:
            return None
        # origin_z + depth * ray_z = landmark_z。
        depth = (self.landmark_z - origin[2]) / ray[2]
        return origin + depth * ray if depth > _MIN_DEPTH else None

    def backproject_depth(self, pose, pixel, depth):
        """返回射线上给定相机系深度处的世界系三维点，用于测深观测。"""
        if not np.isfinite(depth) or depth <= _MIN_DEPTH:
            return None
        origin, ray = self.backproject_ray(pose, pixel)
        return origin + depth * ray

    def residual(self, pose, point, pixel):
        """像素残差 z_obs - h，正深度时保留画幅外残差供优化使用。"""
        prediction = self.project(pose, point, require_visible=False)
        if prediction is None:
            raise ValueError("重投影需要有限且为正的相机深度")
        return pixel - prediction[:2]

    def jacobian(self, pose, point):
        """返回残差对 [x, y, yaw] 与世界系点 [X, Y, Z] 的两个 2×3 雅可比。"""
        R_wb, t_wb = self._body_pose(pose)
        point_b = R_wb.T @ (point - t_wb)
        point_c = self.body_to_camera(point_b)
        x, y, z = point_c
        if not np.all(np.isfinite(point_c)) or z <= _MIN_DEPTH:
            raise ValueError("重投影需要有限且为正的相机深度")
        # 链式法则：针孔除法求导后，乘上坐标变换的导数；残差为观测减预测。
        d_pixel = np.array([[self.fx, 0, -self.fx * x / z],
                            [0, self.fy, -self.fy * y / z]]) / z
        d_body_pose = np.column_stack((-R_wb.T[:, :2], [point_b[1], -point_b[0], 0]))
        d_res_body = -d_pixel @ self.R_bc.T
        return d_res_body @ d_body_pose, d_res_body @ R_wb.T

    def depth_prediction(self, pose, point):
        """返回世界系点在该位姿下的相机系深度。"""
        point_b = self.world_to_body(pose, point)
        return float(point_b[0] - self.t_bc[0])

    def depth_residual(self, pose, point, depth):
        """测深残差 z_obs - 深度预测；传感器给出相机系深度。"""
        if not np.all(np.isfinite(point)) or not np.isfinite(depth):
            raise ValueError("测深残差需要有限的世界系点与深度")
        return float(depth - self.depth_prediction(pose, point))

    def depth_jacobian(self, pose, point):
        """返回深度残差对 [x, y, yaw] 与世界系点 [X, Y, Z] 的两个 1×3 雅可比。"""
        R_wb, t_wb = self._body_pose(pose)
        point_b = R_wb.T @ (point - t_wb)
        if not np.all(np.isfinite(point_b)):
            raise ValueError("测深雅可比需要有限的世界系点")
        # 相机系深度 = p_b[0] - t_bc[0]；预测对位姿的导数是 [-c, -s, p_b[1]]。
        d_pose = np.array([[R_wb[0, 0], R_wb[1, 0], -point_b[1]]])
        d_point = np.array([[-R_wb[0, 0], -R_wb[1, 0], 0.0]])
        return d_pose, d_point

    def depth_variance(self, depth):
        """测深测量方差；meta 里没有测深传感器描述时返回 None。"""
        if self.depth_sigma_per_m2 is None or not np.isfinite(depth):
            return None
        sigma = self.depth_sigma_per_m2 * float(depth) ** 2
        return float(max(sigma, 1e-6) ** 2)
