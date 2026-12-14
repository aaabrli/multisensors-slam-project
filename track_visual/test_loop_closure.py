"""回环几何验收与两套共享序列回归。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from .camera_data import PROJECT, load_sequence
from .loop_closure import verify_geometry
from .planar_geometry import rotation
from .run_slam import run_slam
from slam_platform import evaluate_poses


class LoopClosureTest(unittest.TestCase):
    def test_geometry_recovers_shuffled_pair(self):
        current = np.array([[1., 2.], [2., -3.], [5., 1.], [6., -1.], [8., 4.]])
        delta = np.array([1.4, -0.3, .16])
        reference = (current @ rotation(delta[2]).T + delta[:2])[[3, 1, 2, 0, 4]]
        fitted, inliers, error = verify_geometry(reference, current, delta + [0.4, 0., .02])
        assert_allclose(fitted, delta, atol=1e-12)
        self.assertEqual(inliers, 5)
        self.assertLess(error, 1e-12)

    def test_degenerate_loop_rejected(self):
        line = np.column_stack((np.arange(5.), np.zeros(5)))
        self.assertIsNone(verify_geometry(line, line, np.zeros(3)))
        self.assertIsNone(verify_geometry(line[:3], line[:3], np.zeros(3)))

    def test_shared_sequences(self):
        for name, upper in (("loop_seed0_ideal", .9), ("loop_seed0", 2.1)):
            with self.subTest(sequence=name):
                path = PROJECT / "data" / name
                result = run_slam(path)
                seq = load_sequence(path)
                metrics = evaluate_poses(result.times, result.poses, seq.gt_times, seq.gt_poses)
                self.assertLess(metrics.ate, upper)
                self.assertGreaterEqual(len(result.loop_edges), 4)
                self.assertLess(result.graph_report.chi2_after, result.graph_report.chi2_before)
                assert_allclose(result.poses[0], seq.gt_poses[0])
