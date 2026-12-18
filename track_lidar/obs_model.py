"""A 线的观测模型：激光距离-方位，以及相机反投影的平面位置伪测量（E6 用）。

契约（docs/02 §4）：
- residual 与 jacobian 共用同一个 `_h(·)`；
- 角度分量由模型自己给出 `angle_mask`；
- `validate` 的统计量统一为马氏距离平方；
- 模块底部注册到 `OBS_REGISTRY`，内核只按名字查表。
"""
from __future__ import annotations

import numpy as np

from .platform_link import CAMERA, backproject_pixel, wrap_angle


OBS_REGISTRY: dict = {}


def is_positive_definite(s) -> bool:
    """对称化后能否 Cholesky 分解（数值正定判据）。"""
    s = np.asarray(s, dtype=float)
    s = 0.5 * (s + s.T)
    try:
        np.linalg.cholesky(s)
        return True
    except np.linalg.LinAlgError:
        return False


def mahalanobis_d2(nu, s) -> float:
    """马氏距离平方，带正定防御。

    数值上 S 可能因为状态协方差接近奇异而不再是正定矩阵（实测无噪声序列在
    t≈55.4 s 出现过 d2 = -15150 这种负值：负 d2 一定会通过任何上界门限，随后
    就是错误关联）。这里先对称化并做 Cholesky 检查，必要时逐步加微小抖动；
    仍不正定就返回 -1，调用方一律按「无效测量」处理。
    """
    s = np.asarray(s, dtype=float)
    s = 0.5 * (s + s.T)
    jitter = 1e-12 * max(1.0, float(np.trace(s)))
    pd = False
    for _ in range(4):
        try:
            np.linalg.cholesky(s)
            pd = True
            break
        except np.linalg.LinAlgError:
            s = s + np.eye(s.shape[0]) * jitter
            jitter *= 100.0
    if not pd:
        return -1.0
    try:
        d2 = float(nu @ np.linalg.solve(s, nu))
    except np.linalg.LinAlgError:
        return -1.0
    return d2 if np.isfinite(d2) else -1.0


def numerical_jacobian(func, x, step: float = 1e-6) -> np.ndarray:
    """中心差分数值雅可比。func 把 (n,) 映射到 (m,)，返回 (m, n)。"""
    x = np.asarray(x, dtype=float).reshape(-1)
    base = np.asarray(func(x), dtype=float).reshape(-1)
    jac = np.zeros((base.shape[0], x.shape[0]), dtype=float)
    for i in range(x.shape[0]):
        h = step * max(1.0, abs(float(x[i])))
        xp = x.copy()
        xp[i] += h
        xm = x.copy()
        xm[i] -= h
        jac[:, i] = (
            np.asarray(func(xp), dtype=float).reshape(-1)
            - np.asarray(func(xm), dtype=float).reshape(-1)
        ) / (2.0 * h)
    return jac


class ObsModel:
    """观测模型的公共外壳。子类覆盖 `_h` / `jacobian` / `covariance`。

    属性：`name`、`dim_z`、`owner`、`angle_mask`（bool 元组，标记哪些分量是角度）。
    """

    name: str = ""
    dim_z: int = 0
    owner: str = ""
    angle_mask: tuple = ()

    def _h(self, x_v, landmark, ctx=None) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    # ---- 三个纯函数 ----
    def h(self, x_v, landmark, ctx=None) -> np.ndarray:
        """预测测量。"""
        return np.asarray(self._h(x_v, landmark, ctx), dtype=float)

    def residual(self, z, x_v, landmark, ctx=None) -> np.ndarray:
        """nu = z - h(·)，角度分量按 angle_mask 折到 (-pi, pi]。"""
        nu = np.asarray(z, dtype=float).reshape(-1) - self.h(x_v, landmark, ctx)
        for i, is_angle in enumerate(self.angle_mask):
            if is_angle:
                nu[i] = wrap_angle(nu[i])
        return nu

    def jacobian(self, x_v, landmark, ctx=None):  # pragma: no cover
        raise NotImplementedError

    def covariance(self, ctx=None) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def init_inverse(self, z, x_v, ctx=None):  # pragma: no cover
        """反向观测：由 (位姿, 测量) 反解地标位置。

        返回 (地标 xy, G_p = d(地标)/d(位姿), G_z = d(地标)/d(测量))。
        地标初始化的协方差必须走同一套雅可比，不许另写一份公式。
        """
        raise NotImplementedError

    def local_point(self, z, x_v, ctx=None):  # pragma: no cover
        """把测量换算成机体坐标系下的点，供关键帧之间的配准使用（回环用）。"""
        raise NotImplementedError

    # ---- 组合使用 ----
    def innovation(self, z, x_v, landmark, p_blocks, ctx=None):
        """返回 (nu, S)。p_blocks = (P_vv(3x3), P_vm(3x2), P_mm(2x2))。"""
        p_vv, p_vm, p_mm = (np.asarray(b, dtype=float) for b in p_blocks)
        h_x, h_m = self.jacobian(x_v, landmark, ctx)
        s = (
            h_x @ p_vv @ h_x.T
            + h_x @ p_vm @ h_m.T
            + h_m @ p_vm.T @ h_x.T
            + h_m @ p_mm @ h_m.T
            + self.covariance(ctx)
        )
        nu = self.residual(z, x_v, landmark, ctx)
        return nu, s

    def validate(self, z, x_v, landmark, p_blocks, ctx=None):
        """返回 (马氏距离平方, nu, S)。统计量与创新同源。"""
        nu, s = self.innovation(z, x_v, landmark, p_blocks, ctx)
        d2 = mahalanobis_d2(nu, s)
        return d2, nu, s

    def linearize(self, z, x_v, landmark, p_blocks, ctx=None):
        """一次返回 (d2, nu, h_x, h_m, r)，供关联器在一次扫描内缓存。

        d2 与 validate 同源：同一份 h、R、nu，不另写公式。
        关联器拿 h_x/h_m/r 拼联合 S，避免在每个 JCBB 分支节点上重调观测模型。
        """
        h_x, h_m = self.jacobian(x_v, landmark, ctx)
        r = self.covariance(ctx)
        p_vv, p_vm, p_mm = (np.asarray(b, dtype=float) for b in p_blocks)
        s = (
            h_x @ p_vv @ h_x.T
            + h_x @ p_vm @ h_m.T
            + h_m @ p_vm.T @ h_x.T
            + h_m @ p_mm @ h_m.T
            + r
        )
        nu = self.residual(z, x_v, landmark, ctx)
        d2 = mahalanobis_d2(nu, s)
        return d2, nu, h_x, h_m, r

    # 供测试与报告使用：解析 vs 数值
    def check_jacobian(self, x_v, landmark, ctx=None, step: float = 1e-6):
        jx = numerical_jacobian(lambda v: self._h(v, landmark, ctx), np.asarray(x_v, dtype=float), step)
        jm = numerical_jacobian(lambda m: self._h(x_v, m, ctx), np.asarray(landmark, dtype=float), step)
        h_x, h_m = self.jacobian(x_v, landmark, ctx)
        return jx, jm, h_x, h_m


class LidarRangeBearing(ObsModel):
    """激光距离-方位：z = [r, phi]，phi 是角度分量（owner A）。"""

    def __init__(self, sigma_range: float = 0.05, sigma_bearing: float = 0.01):
        self.name = "lidar_rb"
        self.dim_z = 2
        self.owner = "A"
        self.angle_mask = (False, True)
        self.sigma_range = float(sigma_range)
        self.sigma_bearing = float(sigma_bearing)

    def _h(self, x_v, landmark, ctx=None) -> np.ndarray:
        dx = float(landmark[0]) - float(x_v[0])
        dy = float(landmark[1]) - float(x_v[1])
        rng = float(np.hypot(dx, dy))
        phi = wrap_angle(np.arctan2(dy, dx) - float(x_v[2]))
        return np.array([rng, phi], dtype=float)

    def jacobian(self, x_v, landmark, ctx=None):
        dx = float(landmark[0]) - float(x_v[0])
        dy = float(landmark[1]) - float(x_v[1])
        q = dx * dx + dy * dy
        rng = float(np.sqrt(q))
        h_x = np.array(
            [[-dx / rng, -dy / rng, 0.0],
             [dy / q, -dx / q, -1.0]],
            dtype=float,
        )
        h_m = np.array(
            [[dx / rng, dy / rng],
             [-dy / q, dx / q]],
            dtype=float,
        )
        return h_x, h_m

    def covariance(self, ctx=None) -> np.ndarray:
        return np.diag([self.sigma_range ** 2, self.sigma_bearing ** 2])

    def init_inverse(self, z, x_v, ctx=None):
        """极坐标测量 → 世界系地标位置（闭式，含雅可比）。"""
        rng = float(z[0])
        a = float(x_v[2]) + float(z[1])
        ca, sa = np.cos(a), np.sin(a)
        lm = np.array([float(x_v[0]) + rng * ca, float(x_v[1]) + rng * sa], dtype=float)
        g_p = np.array([[1.0, 0.0, -rng * sa], [0.0, 1.0, rng * ca]], dtype=float)
        g_z = np.array([[ca, -rng * sa], [sa, rng * ca]], dtype=float)
        return lm, g_p, g_z

    def local_point(self, z, x_v, ctx=None):
        """极坐标 → 机体系 xy。只用量测本身，与位姿无关（回环配准要用的性质）。"""
        rng = float(z[0])
        phi = float(z[1])
        return np.array([rng * np.cos(phi), rng * np.sin(phi)], dtype=float)


class CameraPlanarPosition(ObsModel):
    """相机伪测量：像素反投到已知高度平面，得到世界系 xy 位置（owner A，E6 用）。

    残差在 world 系：r = z - lm，其中 z = backproject(pose, u, v) 由像素与已知高度平面
    唯一确定；于是 H_m = I，H_x = d(backproject)/d(pose)（数值差分，不是零）——
    位姿估计变差时，同一条像素射线给出的世界点会跟着变，这一项就是相机对位姿的信息。
    像素噪声经 G = d(xy)/d(u,v) 传播成 R；地标入状态时用同一个 d(xy)/d(pose) 做 G_p。
    """

    def __init__(self, sigma_px: float = 1.0, min_depth: float = 0.5):
        self.name = "cam_planar"
        self.dim_z = 2
        self.owner = "A"
        self.angle_mask = (False, False)
        self.sigma_px = float(sigma_px)
        self.min_depth = float(min_depth)

    def _h(self, x_v, landmark, ctx=None) -> np.ndarray:
        return np.asarray(landmark, dtype=float).reshape(2)

    def _pixel_pose_jacobian(self, pose, ctx=None) -> np.ndarray:
        """d(世界 xy)/d(位姿)：中心差分，像素与高度平面固定。"""
        ctx = ctx or {}
        u = float(ctx.get("u", 0.0))
        v = float(ctx.get("v", 0.0))
        camera = ctx.get("camera") or CAMERA
        landmark_z = float(ctx.get("landmark_z", 1.2))

        def point(p):
            xy = backproject_pixel(p, u, v, landmark_z=landmark_z, camera=camera)
            return np.zeros(2, dtype=float) if xy is None else np.asarray(xy, dtype=float)

        jac = numerical_jacobian(point, np.asarray(pose, dtype=float).reshape(3))
        if not np.all(np.isfinite(jac)):
            return np.zeros((2, 3), dtype=float)
        return jac

    def jacobian(self, x_v, landmark, ctx=None):
        return self._pixel_pose_jacobian(x_v, ctx), np.eye(2, dtype=float)

    def covariance(self, ctx=None) -> np.ndarray:
        ctx = ctx or {}
        pose = np.asarray(ctx["pose"], dtype=float).reshape(3)
        camera = ctx.get("camera") or CAMERA
        landmark_z = float(ctx.get("landmark_z", 1.2))

        def project(uv):
            xy = backproject_pixel(
                pose, float(uv[0]), float(uv[1]), landmark_z=landmark_z, camera=camera
            )
            return np.full(2, np.nan) if xy is None else np.asarray(xy, dtype=float)

        jac = numerical_jacobian(project, np.array([ctx["u"], ctx["v"]], dtype=float))
        if not np.all(np.isfinite(jac)):
            jac = np.zeros((2, 2), dtype=float)
        return jac @ (self.sigma_px ** 2 * np.eye(2)) @ jac.T

    def measurement(self, pose, u, v, camera=None, landmark_z: float = 1.2):
        """像素 → 世界系 xy；反投影不可用时返回 None。"""
        return backproject_pixel(pose, float(u), float(v), landmark_z=landmark_z,
                                 camera=camera or CAMERA)

    def init_inverse(self, z, x_v, ctx=None):
        """伪测量本身已是世界系 xy；地标初始位置 = z，
        位姿误差经 G_p = d(xy)/d(pose) 进入地标协方差（与像素噪声互不相干）。"""
        return (np.asarray(z, dtype=float).reshape(2),
                self._pixel_pose_jacobian(x_v, ctx),
                np.eye(2, dtype=float))

    def local_point(self, z, x_v, ctx=None):
        """相机伪测量是世界系 xy；转到机体系需借用当前位姿（报告的已知取舍）。"""
        xy = np.asarray(z, dtype=float).reshape(2)
        th = float(x_v[2])
        c, s = np.cos(th), np.sin(th)
        dx = xy[0] - float(x_v[0])
        dy = xy[1] - float(x_v[1])
        return np.array([c * dx + s * dy, -s * dx + c * dy], dtype=float)


OBS_REGISTRY["lidar_rb"] = LidarRangeBearing()
OBS_REGISTRY["cam_planar"] = CameraPlanarPosition()
