from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import evaluate_poses, load_sequence
from track_vio.tight_coupled import _imu_sample_windows, run_tight_vio, run_legacy_vio


class NoisySequenceTest(unittest.TestCase):
    def test_estimate_without_reference_trajectory_or_map(self):
        directory = PROJECT / "data" / "loop_seed0"
        seq = load_sequence(directory)
        truth = seq.gt_poses.copy()
        # 只保留平台约定的初始位姿。评分在求解完成后才接触其余真值。
        seq.gt_poses[1:] = np.nan
        seq.gt_map[:] = np.nan
        with patch("track_vio.dense_vio.load_sequence", return_value=seq), \
             patch("track_visual.visual_odometry.load_sequence", return_value=seq):
            result, _ = run_tight_vio(directory)
        metrics = evaluate_poses(result.times, result.poses, seq.gt_times, truth)
        self.assertLess(metrics.ate, 1.0)
        self.assertLess(metrics.rpe, 0.03)
        self.assertEqual(len(result.times), 1857)
        self.assertEqual(len(result.indices), 373)
        self.assertTrue(result.graph_report.converged)
        self.assertTrue(all(w.visual_factors > 0 for w in result.reports))
        self.assertTrue(all(w.solve.converged for w in result.reports))
        self.assertTrue(all(w.solve.chi2_after <= w.solve.chi2_before for w in result.reports))

    def test_samples_in_every_camera_period(self):
        seq = load_sequence(PROJECT / "data" / "loop_seed0")
        times = np.arange(round(seq.events[-1][0] * 10) + 1) / 10
        for stride in (1, 2, 5):
            windows = _imu_sample_windows(seq, times, imu_stride=stride)
            stamps = np.array([[s.t for s in window] for window in windows])
            self.assertEqual(stamps.shape, (len(times) - 1, 10 // stride))
            np.testing.assert_allclose(stamps[:, -1], times[1:], atol=1e-9, rtol=0)
            np.testing.assert_allclose(np.diff(stamps.ravel()), stride / 100, atol=1e-9, rtol=0)


class LegacyEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result, cls.sequence = run_legacy_vio(
            PROJECT / "data" / "loop_seed0_ideal",
            keyframe_stride=5,
            window=12,
            advance=6,
            iterations=10,
        )

    def test_ideal_sequence_reconstructs_shared_trajectory(self):
        metrics = evaluate_poses(
            self.result.times,
            self.result.poses,
            self.sequence.gt_times,
            self.sequence.gt_poses,
        )
        self.assertLess(metrics.ate, 0.01)
        self.assertLess(metrics.rpe, 0.005)

    def test_every_window_reduces_finite_joint_cost(self):
        self.assertGreater(len(self.result.reports), 10)
        windows_with_visual = 0
        for report in self.result.reports:
            self.assertTrue(np.isfinite(report.solve.chi2_before))
            self.assertTrue(np.isfinite(report.solve.chi2_after))
            self.assertLessEqual(report.solve.chi2_after, report.solve.chi2_before)
            windows_with_visual += report.visual_factors > 0
        # 轨迹中允许出现没有相机观测的窗口，但主线必须实际使用视觉因子。
        self.assertGreater(windows_with_visual, len(self.result.reports) // 3)


if __name__ == "__main__":
    unittest.main()
