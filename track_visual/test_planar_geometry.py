"""米制位姿、退化三角化和两套共享序列的回归测试。"""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from .camera_data import PROJECT
from .planar_geometry import compose, estimate_relative, initialize_point, relative, rotation, triangulate
from .visual_odometry import run_odometry
from slam_platform import evaluate_poses, load_sequence


class PlanarGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = PROJECT / "data" / "loop_seed0_ideal"
        cls.camera, cls.ideal = run_odometry(cls.directory)

    def test_relative_metric_and_outlier(self):
        delta = np.array([0.9, 0.12, 0.3])
        curr = np.array([[4., 3.], [5., 2.], [3., -2.], [5., -1.]])
        ref = curr @ rotation(delta[2]).T + delta[:2]
        ref[-1] += [10, 10]
        result, count = estimate_relative(ref, curr, delta + [0.1, -0.1, 0.02],
                                          pixel_sigma=1., focal=300., height_gap=.7,
                                          camera_offset=np.zeros(2))
        self.assertEqual(count, 3)
        assert_allclose(result, delta, atol=1e-12)
        pose = np.array([4., -3., 3.0])
        assert_allclose(relative(pose, compose(pose, delta)), delta, atol=1e-12)

    def test_triangulation_and_low_parallax(self):
        a, b = np.zeros(3), np.array([0., 1.3, 0.])
        point = np.array([4., 0.4, self.camera.landmark_z])
        uv_a, uv_b = (self.camera.project(pose, point)[:2] for pose in (a, b))
        assert_allclose(triangulate(self.camera, a, uv_a, b, uv_b), point, atol=1e-12)
        self.assertIsNone(triangulate(self.camera, a, uv_a, a, uv_a))
        fallback, method = initialize_point(self.camera, [(a, uv_a), (a, uv_a)])
        self.assertEqual(method, "height")
        assert_allclose(fallback, point, atol=1e-12)

    def test_shared_sequences(self):
        for name, result, upper in (("loop_seed0_ideal", self.ideal, 4.),
                                     ("loop_seed0", run_odometry(PROJECT / "data" / "loop_seed0")[1], 8.)):
            with self.subTest(name=name):
                seq = load_sequence(PROJECT / "data" / name)
                metrics = evaluate_poses(result.times, result.poses, seq.gt_times, seq.gt_poses)
                self.assertLess(metrics.ate, upper)
                self.assertLess(metrics.rpe, 0.5)
                self.assertTrue(np.all(np.isfinite(result.poses)))
                self.assertGreater(len(result.landmarks), 0)
