"""track_lidar/ntuviral 的自检（全部用合成场景，不依赖真实数据）。

覆盖：SE(3) 与四元数、体素键与平面地图（含线状退化体素）、
点面 ICP 的位姿恢复与鲁棒性（跟踪口径：初值误差远小于体素边长）、
雅可比与「有符号残差」的配对（query 给的是绝对值，配错会翻号）、
TUM 读写往返、关联与 RPE/ATE 口径。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from track_lidar.ntuviral import icp
from track_lidar.ntuviral.dataset import read_tum
from track_lidar.ntuviral.run_lio import associate, error_stats, translational_rpe
from track_lidar.ntuviral.se3 import (expm_so3, matrix_to_quat, quat_to_matrix, se3_direct,
                                      skew, transform_points, umeyama_rigid, write_tum)

STEP = 0.2


def _grid(axis_lo: float, axis_hi: float, fixed_axis: int, fixed_value: float,
          z_lo: float = 0.0, z_hi: float = 6.0, z_step: float = STEP) -> np.ndarray:
    """一堵竖直墙：沿某个水平轴与 z 方向铺满网格。"""
    a = np.arange(axis_lo, axis_hi, STEP)
    b = np.arange(z_lo, z_hi, z_step)
    A, B = np.meshgrid(a, b)
    pts = np.zeros((A.size, 3))
    other = 1 - fixed_axis
    pts[:, fixed_axis] = fixed_value
    pts[:, other] = A.ravel()
    pts[:, 2] = B.ravel()
    return pts


def make_scene(seed: int = 0) -> np.ndarray:
    """合成场景：地面 z=0 + 两堵互相垂直的墙 + 一堵斜墙（点距 0.2 m）。

    体素取 1 m 时每个体素约 25 个点，够触发平面判定。
    """
    rng = np.random.default_rng(seed)
    g = np.arange(-20.0, 20.0, STEP)
    GX, GY = np.meshgrid(g, g)
    ground = np.column_stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)])
    walls = [
        _grid(-20.0, 20.0, 0, -18.0),      # x = -18，法向沿 x
        _grid(-20.0, 20.0, 1, 20.0),       # y = 20，法向沿 y
    ]
    # 斜墙：过原点的竖直平面，法向 (1,1,0)/√2
    u = np.arange(-20.0, 20.0, STEP)
    w = np.arange(0.0, 6.0, STEP)
    U, W = np.meshgrid(u, w)
    diag = np.column_stack([U.ravel() / np.sqrt(2.0), -U.ravel() / np.sqrt(2.0), W.ravel()])
    walls.append(diag)
    scene = np.concatenate([ground] + walls, axis=0)
    return scene + rng.normal(scale=0.005, size=scene.shape)


class TestSe3(unittest.TestCase):
    def test_direct_uses_exact_rotation(self):
        xi = np.array([0.1, -0.2, 0.05, 0.3, 0.0, -0.1])
        T = se3_direct(xi)
        np.testing.assert_allclose(T[:3, :3], expm_so3(xi[:3]), atol=1e-12)
        np.testing.assert_allclose(T[:3, 3], xi[3:], atol=1e-12)

    def test_expm_properties(self):
        w = np.array([0.2, -0.3, 0.15])
        R = expm_so3(w)
        np.testing.assert_allclose(expm_so3(w * 1e-6), np.eye(3) + skew(w * 1e-6), atol=1e-11)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)

    def test_quaternion_roundtrip(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            R = expm_so3(rng.normal(size=3))
            q = matrix_to_quat(R)
            np.testing.assert_allclose(quat_to_matrix(q), R, atol=1e-12)

    def test_umeyama_recovers_rigid_transform(self):
        rng = np.random.default_rng(2)
        src = rng.normal(size=(50, 3))
        R = expm_so3([0.3, -0.2, 0.1])
        t = np.array([1.5, -2.0, 0.7])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        dst = transform_points(T, src)
        R_est, t_est = umeyama_rigid(src, dst)
        np.testing.assert_allclose(R_est, R, atol=1e-10)
        np.testing.assert_allclose(t_est, t, atol=1e-10)


class TestVoxelMap(unittest.TestCase):
    def test_voxel_key_same_for_same_voxel(self):
        pts = np.array([[0.1, 0.2, 0.3], [0.9, 0.4, 0.6], [1.1, 0.5, 0.7]])
        keys = icp.voxel_key(pts, 1.0)
        self.assertEqual(int(keys[0]), int(keys[1]))          # 同属 [0,1)³
        self.assertNotEqual(int(keys[0]), int(keys[2]))        # 前者 [0]、后者 [1]
        # 键的排序与格坐标的字典序一致（保证 searchsorted 可用）
        q = np.floor(pts / 1.0).astype(np.int64)
        order_keys = np.argsort(keys)
        order_grid = np.lexsort((q[:, 2], q[:, 1], q[:, 0]))
        np.testing.assert_array_equal(order_keys, order_grid)

    def test_voxel_key_bijective_on_neighbours(self):
        key0 = int(icp.voxel_key(np.zeros((1, 3)), 1.0)[0])
        keys = [key0 + dx * (1 << 42) + dy * (1 << 21) + dz
                for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
        self.assertEqual(len(set(keys)), 27)

    def test_add_and_query_ground_plane(self):
        g = np.arange(-10.0, 10.0, 0.2)
        GX, GY = np.meshgrid(g, g)
        pts = np.column_stack([GX.ravel(), GY.ravel(), np.full(GX.size, 2.0)])
        m = icp.PlaneMap(size=1.0, min_points=8)
        m.add(pts)
        self.assertAlmostEqual(m.stats()["points"], float(pts.shape[0]))
        query = pts[:200] + np.array([0.0, 0.0, 1e-3])
        mean, normal, ok, res = m.query(query)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(np.abs(normal[:, 2]), 1.0, atol=1e-6)
        self.assertTrue(np.all(res < 1e-2))
        # 离地面很远的点应当找不到平面
        _, _, ok2, _ = m.query(np.array([[0.0, 0.0, 40.0]]))
        self.assertFalse(bool(ok2[0]))

    def test_query_uses_neighbour_voxel(self):
        g = np.arange(-5.0, 5.0, 0.2)
        GX, GY = np.meshgrid(g, g)
        pts = np.column_stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)])
        m = icp.PlaneMap(size=0.5, min_points=8)
        m.add(pts)
        # 点在相邻体素里（离自己的格 0.4 m），要靠 26 邻居才找得到
        _, normal, ok, res = m.query(np.array([[0.25, 0.25, 0.4]]))
        self.assertTrue(bool(ok[0]))
        self.assertAlmostEqual(abs(float(normal[0, 2])), 1.0, places=6)
        self.assertLess(float(res[0]), 0.5)

    def test_degenerate_line_voxel_is_rejected(self):
        m = icp.PlaneMap(size=1.0, min_points=8)
        line = np.column_stack([np.linspace(0.1, 0.9, 40), np.zeros(40), np.zeros(40)])
        m.add(line)
        self.assertEqual(int(m.valid.sum()), 0)          # 一条线定不了平面
        gx, gy = np.meshgrid(np.arange(0.1, 0.9, 0.1), np.arange(0.1, 0.9, 0.1))
        plane = np.column_stack([gx.ravel() + 2.0, gy.ravel(), np.full(gx.size, 0.5)])
        m.add(plane)
        self.assertTrue(bool(m.valid.any()))             # 另一个格里的面片能判平面
        # 线所在的那格仍然不是平面
        key = icp.voxel_key(np.array([[0.5, 0.0, 0.0]]), 1.0)[0]
        pos = int(np.searchsorted(m.keys, key))
        self.assertEqual(int(m.keys[pos]), int(key))
        self.assertFalse(bool(m.valid[pos]))

    def test_sparse_voxel_is_not_planar(self):
        rng = np.random.default_rng(3)
        m = icp.PlaneMap(size=1.0, min_points=8)
        m.add(rng.normal(size=(5, 3)))
        self.assertEqual(int(m.valid.sum()), 0)


class TestIcp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = make_scene()
        cls.pmap = icp.PlaneMap(size=1.0, min_points=8)
        cls.pmap.add(cls.scene)
        cls.moving = icp.downsample(cls.scene, 0.3)

    def _scan_at(self, T_true: np.ndarray, radius: float = 22.0) -> np.ndarray:
        near = self.scene[np.linalg.norm(self.scene - T_true[:3, 3], axis=1) < radius]
        return icp.downsample(near, 0.3)

    def test_recovers_pose_from_small_offset(self):
        R_true = expm_so3([0.01, -0.02, 0.03])
        T_true = np.eye(4)
        T_true[:3, :3] = R_true
        T_true[:3, 3] = [2.0, -1.0, 0.8]
        pts_local = transform_points(np.linalg.inv(T_true), self._scan_at(T_true))
        T_init = se3_direct(np.array([0.002, 0.004, -0.003, 0.06, -0.05, 0.04])) @ T_true
        T_est, info = icp.icp_scan_to_map(self.pmap, pts_local, T_init, max_iter=40)
        self.assertGreater(info["pairs"], 500)
        self.assertLess(float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])), 5e-3)
        self.assertLess(float(np.linalg.norm(T_est[:3, :3] - T_true[:3, :3])), 5e-3)

    def test_recovers_pose_from_identity_when_pose_is_identity(self):
        pts_local = self._scan_at(np.eye(4))
        T_est, info = icp.icp_scan_to_map(self.pmap, pts_local, np.eye(4), max_iter=20)
        self.assertGreater(info["pairs"], 500)
        self.assertLess(float(np.linalg.norm(T_est[:3, 3])), 2e-3)
        self.assertTrue(info["converged"])

    def test_residual_converges_to_noise_level(self):
        pts_local = self._scan_at(np.eye(4))
        _, info = icp.icp_scan_to_map(self.pmap, pts_local, np.eye(4), max_iter=20)
        self.assertLess(info["res_mean"], 0.02)          # 合成噪声 0.005 m，残差应同量级

    def test_robust_to_outliers(self):
        rng = np.random.default_rng(4)
        T_true = np.eye(4)
        T_true[:3, 3] = [1.0, 0.0, 0.5]
        pts = self._scan_at(T_true)
        pts_local = transform_points(np.linalg.inv(T_true), pts)
        noise = rng.normal(scale=0.01, size=pts_local.shape)
        outlier = rng.uniform(-30, 30, size=(int(0.3 * pts_local.shape[0]), 3))
        noisy = np.concatenate([pts_local + noise, outlier])
        T_init = se3_direct(np.array([0.0, 0.0, 0.01, 0.07, 0.02, 0.05])) @ T_true
        T_est, _ = icp.icp_scan_to_map(self.pmap, noisy, T_init, max_iter=40, max_res=0.5, huber=0.2)
        self.assertLess(float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])), 0.1)

    def test_icp_without_map_reports_empty(self):
        empty = icp.PlaneMap(size=1.0)
        T, info = icp.icp_scan_to_map(empty, np.zeros((100, 3)), np.eye(4))
        self.assertEqual(info["pairs"], 0)
        np.testing.assert_allclose(T, np.eye(4))


class TestIcpJacobian(unittest.TestCase):
    """雅可比对应的是**有符号**残差，而 PlaneMap.query 返回的是 |残差|。

    两者配错（把 query 的绝对值直接当残差用）会让负残差那半边的梯度翻号。
    本数据上负残差占六成，b 里正负两半互相抵消，解算器于是在离真值几厘米处
    假收敛：实测停住时位置误差 0.0289 m，而沿「指向真值」的方向走代价从
    35.77 单调降到 18.82。这两个测试就是钉住这个配对。
    """

    @classmethod
    def setUpClass(cls):
        cls.scene = make_scene()
        cls.pmap = icp.PlaneMap(size=1.0, min_points=8)
        cls.pmap.add(cls.scene)

    def _scan_and_offset(self):
        R_true = expm_so3([0.01, -0.02, 0.03])
        T_true = np.eye(4)
        T_true[:3, :3] = R_true
        T_true[:3, 3] = [2.0, -1.0, 0.8]
        near = self.scene[np.linalg.norm(self.scene - T_true[:3, 3], axis=1) < 22.0]
        pts_local = icp.downsample(transform_points(np.linalg.inv(T_true), near), 0.3)
        T_init = se3_direct(np.array([0.002, 0.004, -0.003, 0.06, -0.05, 0.04])) @ T_true
        return pts_local, T_init

    def _system(self, pts_local: np.ndarray, T: np.ndarray):
        """按解算器 linearize 的写法取残差与雅可比，返回 (有符号残差, J, query 的绝对值)。"""
        P = transform_points(T, pts_local)
        mean, normal, ok, res = self.pmap.query(P)
        sel = np.flatnonzero(ok)
        signed = np.einsum("ij,ij->i", P[sel] - mean[sel], normal[sel])
        n_local = normal[sel] @ T[:3, :3]
        J = np.empty((sel.size, 6))
        J[:, :3] = np.cross(pts_local[sel], n_local)
        J[:, 3:] = n_local
        return signed, J, np.abs(res[sel])

    def test_query_residual_is_unsigned(self):
        pts_local, T_init = self._scan_and_offset()
        signed, _, res_abs = self._system(pts_local, T_init)
        np.testing.assert_allclose(res_abs, np.abs(signed), atol=1e-9)
        # 正负两半都要真实存在，配对错了才会翻号；只有一种符号时这个 bug 看不出来
        self.assertGreater(float(np.mean(signed < 0)), 0.1)
        self.assertGreater(float(np.mean(signed > 0)), 0.1)

    def test_jacobian_is_the_gradient_of_the_signed_residual(self):
        pts_local, T_init = self._scan_and_offset()
        signed, J, _ = self._system(pts_local, T_init)

        def cost(T: np.ndarray) -> float:
            P = transform_points(T, pts_local)
            _, _, ok, res = self.pmap.query(P)
            return float(np.sum(res[ok] ** 2))

        h = 1e-6
        g = np.zeros(6)
        for k in range(6):
            e = np.zeros(6)
            e[k] = h
            g[k] = (cost(T_init @ se3_direct(e)) - cost(T_init @ se3_direct(-e))) / (2 * h)
        # ∂Σr²/∂ξ = 2·Jᵀr，解算器右端项是 b = -(Jᵀr)，所以数值梯度应等于 -2b
        self.assertLess(float(np.linalg.norm(g - 2.0 * (J.T @ signed)) / np.linalg.norm(g)), 0.05)


class TestTumAndMetrics(unittest.TestCase):
    def test_write_read_tum_roundtrip(self):
        rng = np.random.default_rng(5)
        times = np.arange(10, dtype=float) * 0.1
        poses = np.tile(np.eye(4), (10, 1, 1))
        for i in range(10):
            poses[i, :3, :3] = expm_so3(rng.normal(scale=0.1, size=3))
            poses[i, :3, 3] = rng.normal(size=3)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "a.tum"
            write_tum(path, times, poses)
            t2, p2 = read_tum(path)
        np.testing.assert_allclose(t2, times, atol=1e-6)
        np.testing.assert_allclose(p2[:, :3, 3], poses[:, :3, 3], atol=1e-6)
        np.testing.assert_allclose(p2[:, :3, :3], poses[:, :3, :3], atol=1e-6)

    def test_associate_picks_nearest_within_gate(self):
        est = np.array([0.0, 0.4, 1.0, 5.0])
        gt = np.array([0.05, 0.5, 1.02])
        keep, gi = associate(est, gt, max_dt=0.1)
        np.testing.assert_array_equal(keep, [0, 1, 2])
        np.testing.assert_array_equal(gi, [0, 1, 2])

    def test_rpe_zero_for_constant_offset(self):
        times = np.arange(20, dtype=float) * 0.1
        gt = np.column_stack([times, np.zeros(20), np.zeros(20)])
        est = gt + np.array([3.0, -2.0, 1.0])
        self.assertAlmostEqual(translational_rpe(est, gt, times, 1.0), 0.0, places=12)

    def test_rpe_grows_with_scale_error(self):
        times = np.arange(20, dtype=float) * 0.1
        gt = np.column_stack([times * 2.0, np.zeros(20), np.zeros(20)])
        est = gt * 1.05
        rpe = translational_rpe(est, gt, times, 1.0)
        self.assertGreater(rpe, 0.05)
        self.assertLess(rpe, 0.2)

    def test_error_stats_matches_manual(self):
        diff = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
        s = error_stats(diff)
        self.assertAlmostEqual(s["ate_rmse"], np.sqrt(12.5))
        self.assertAlmostEqual(s["max"], 5.0)
        self.assertAlmostEqual(s["median"], 2.5)


if __name__ == "__main__":
    unittest.main()
