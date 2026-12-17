"""B 基线复现与 IMU 开关的回归测试。"""
import unittest
from unittest.mock import patch

import numpy as np

from track_vio.experiments.validate_dense import compare
from track_vio.tight_coupled import PROJECT, _imu_sample_windows, _preintegrate_windows
from track_vio.visual_imu_ba import replay, solve_window, visual_windows
from track_vio.vio_factors import numerical_jacobian
from slam_platform import load_sequence
from track_visual.bundle_adjustment import local_bundle_adjustment
from track_visual.loop_closure import close_loops
from track_visual.lsq import least_squares
from track_visual.visual_odometry import run_odometry


class BaselineAblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = PROJECT / "data" / "loop_seed0"
        cls.cam, cls.vo = run_odometry(data)
        cls.off, cls.idx, cls.windows = visual_windows(cls.cam, cls.vo)
        seq = load_sequence(data)
        times = cls.vo.times[cls.idx]
        samples = _imu_sample_windows(seq, times)
        cls.imu = _preintegrate_windows(seq, times, samples)

    def test_visual_baseline_including_loop_closure(self):
        reference, _ = local_bundle_adjustment(self.cam, self.vo)
        compare(self.vo.times, self.off, self.vo.times, reference)
        actual = close_loops(self.cam, self.vo, self.off)[0]
        expected = close_loops(self.cam, self.vo, reference)[0]
        compare(self.vo.times, actual, self.vo.times, expected)
        altered = self.off.copy()
        altered[3, 2] += 0.001
        with self.assertRaises(ValueError):
            compare(self.vo.times, altered, self.vo.times, reference)

    def test_linearization_and_visual_rows_unchanged(self):
        _, problem, _ = self.windows[0]
        n = len(problem.poses) - 1
        with patch("track_vio.visual_imu_ba.least_squares", wraps=least_squares) as solve:
            solve_window(problem)
            solve_window(problem, self.imu[:n], np.array([1., 0.]))
        visual, fused = solve.call_args_list
        r0, j0 = visual.args[0](visual.args[1])
        fun, initial = fused.args
        r1, j1 = fun(initial)
        np.testing.assert_array_equal(r1[:len(r0)], r0)
        keep = np.r_[np.arange(5*n).reshape(n, 5)[:, :3].ravel(), np.arange(5*n, j1.shape[1])]
        np.testing.assert_array_equal(j1[:len(r0), keep], j0)
        self.assertEqual(len(r1) - len(r0), 5*n)
        numeric = numerical_jacobian(lambda x: fun(x)[0], initial)
        np.testing.assert_allclose(j1, numeric, atol=1e-5, rtol=1e-6)

    def test_fusion_keeps_anchor_and_visual_inputs(self):
        before = [np.array(p.poses) for _, p, _ in self.windows]
        off, _ = replay(self.vo.poses, self.idx, self.windows)
        compare(self.vo.times, off, self.vo.times, self.off)
        result, reports = replay(self.vo.poses, self.idx, self.windows, self.imu)
        np.testing.assert_allclose(result[0], self.vo.poses[0], atol=1e-12)
        self.assertEqual(len(reports), len(self.windows))
        self.assertTrue(all(r.chi2_after <= r.chi2_before for r in reports))
        self.assertGreater(np.linalg.norm(result - self.off), 1e-3)
        for initial, (_, p, _) in zip(before, self.windows, strict=True):
            np.testing.assert_array_equal(initial, p.poses)
