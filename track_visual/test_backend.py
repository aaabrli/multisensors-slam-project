"""优化器与 BA 的单元、契约和实际序列回归测试。"""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .bundle_adjustment import BatchEstimator, ba_block_bounds, between_factor
from .visual_odometry import yaw_rate_from_bearings
from .camera_data import PROJECT, load_camera_frames, load_sequence
from .lsq import least_squares
from .run_slam import run_slam
from .test_frontend import difference
from slam_platform import evaluate_poses


class BackendTest(unittest.TestCase):
    def test_gn_lm_and_schur(self):
        def linearize(x):
            return np.array([x[0] ** 2 - 4, x[1] - x[0] - 1]), np.array([[2 * x[0], 0], [-1, 1]])
        for method in ("gn", "lm"):
            for split in (None, 1):
                x, report = least_squares(linearize, [1., 2.], method=method, split=split)
                assert_allclose(x, [2, 3], atol=1e-5)
                self.assertLess(report.chi2_after, 1e-8)
        self.assertEqual(ba_block_bounds(2, 3), {"pose": (0, 6), "point": (6, 12)})

    def test_yaw_rate_accepts_a_consistent_fast_turn(self):
        # 0.30 rad/帧超过旧的 0.16 预测门限；路标一致时仍应跟上。
        rate = yaw_rate_from_bearings(np.full(4, 0.30), 0.1, 0.0)
        self.assertAlmostEqual(rate, 0.78 * 3.0, places=6)
        held = yaw_rate_from_bearings(np.array([0.30, -0.4, 1.2, -1.1]), 0.1, 0.2)
        self.assertAlmostEqual(held, 0.2)

    def test_between_jacobians(self):
        a, b = np.array([9., 1.2, .3]), np.array([9.7, 4.2, -.2])
        z = np.zeros(3)
        _, A, B = between_factor(a, b, z)
        assert_allclose(A, difference(lambda p: between_factor(p, b, z)[0], a, 1e-5), atol=1e-8)
        assert_allclose(B, difference(lambda p: between_factor(a, p, z)[0], b, 1e-5), atol=1e-8)

    def test_factor_copies_input_and_keeps_first_pose(self):
        camera, _ = load_camera_frames(PROJECT / "data" / "loop_seed0_ideal")
        p = BatchEstimator(camera)
        p.add_pose(0., np.zeros(3))
        p.add_pose(1., [2., .2, .1])
        z, R = np.array([1., 0., 0.]), np.eye(3)
        p.add_factor("between", (0, 1), z, R)
        z[:] = -2.
        R[:] = -2.
        report = p.solve()
        assert_array_equal(p.poses[0], np.zeros(3))
        assert_allclose(p.poses[1], [1, 0, 0], atol=1e-5)
        self.assertLess(report.chi2_after, report.chi2_before)

    def test_ba_on_shared_noisy_sequence(self):
        path = PROJECT / "data" / "loop_seed0"
        result = run_slam(path, use_loop=False)
        seq = load_sequence(path)
        metrics = evaluate_poses(result.times, result.poses, seq.gt_times, seq.gt_poses)
        self.assertLess(metrics.ate, 3.5)
        self.assertLess(metrics.rpe, 0.22)
        self.assertTrue(result.reports)
        self.assertTrue(all(r.chi2_after <= r.chi2_before + 1e-9 for r in result.reports))
