"""关键帧间积分、端点修正与角度跨界。"""
import unittest

import numpy as np

from track_vio.dense_vio import propagate, prepare, solve
from track_vio.tight_coupled import PROJECT
from slam_platform import load_sequence
from track_visual.bundle_adjustment import correct_frames
from track_visual.loop_closure import close_loops
from unittest.mock import patch
from track_vio.event_buffer import ImuSample


class DensePropagationTest(unittest.TestCase):
    def test_switch_and_keyframe_invariance(self):
        path = PROJECT / "data" / "loop_seed0_ideal"
        data = prepare(path)
        seq = load_sequence(path)
        off = solve(data, None, use_imu=False)
        np.testing.assert_array_equal(off.poses, data.loop)
        with patch("track_vio.dense_vio.close_loops", wraps=close_loops) as detect:
            result = solve(data, seq)
        self.assertEqual(result.loop_mode, "redetect")
        self.assertEqual(detect.call_count, 1)
        self.assertIs(detect.call_args.args[2], result.local)
        with patch("track_vio.dense_vio.close_loops") as detect:
            fixed = solve(data, None, use_imu=False, loop_mode="fixed")
            local = solve(data, None, use_imu=False, use_loop=False)
        detect.assert_not_called()
        np.testing.assert_array_equal(fixed.poses, data.loop)
        np.testing.assert_array_equal(local.poses, data.local)
        self.assertEqual(fixed.loop_count, len(data.edges))
        self.assertEqual(local.loop_count, 0)
        np.testing.assert_array_equal(result.times, data.times)
        self.assertTrue(all(w.solve.converged for w in result.reports))
        # 使用同一组优化后关键帧恢复旧插值，检查端点不动且中间帧有更新。
        idx = result.indices
        interp = correct_frames(data.raw, idx, result.local[idx])
        np.testing.assert_allclose(result.local[idx], interp[idx], rtol=0, atol=1e-12)
        self.assertGreater(np.linalg.norm(result.local-interp), 1e-5)

    def test_variable_intervals_and_bias(self):
        ts = np.array([0., .1, .2, .3, .4, .5, .6])
        idx = np.array([0, 5, 6])
        t = ts[idx]
        pose = np.c_[t + t**2, np.zeros((len(t), 2))]
        speed = np.c_[1 + 2*t, 0*t]
        imu = [[ImuSample(x, np.array([0., 0., .01]), np.array([2.1, -.1, 0.]))
                for x in (end - .06, end)] for end in ts[1:]]
        p = propagate(ts, idx, pose, speed, imu, np.array([.01, .1, -.1]))
        np.testing.assert_allclose(p[:, 0], ts + ts**2, atol=1e-12)
        np.testing.assert_allclose(p[:, 1:], 0., atol=1e-12)
        np.testing.assert_array_equal(p[idx], pose)

    def test_endpoint_residual_and_short_arc(self):
        ts = np.array([0., .25, .5, .75, 1.])
        pose = np.array([[0., 0., np.pi-.1], [1., 0., -np.pi+.1]])
        imu = [[ImuSample(x, np.zeros(3), np.zeros(3))] for x in ts[1:]]
        p = propagate(ts, [0, 4], pose, np.array([[0., 0.], [2., 0.]]), imu, np.zeros(3))
        np.testing.assert_allclose(p[:, 0], ts**2, atol=1e-12)
        np.testing.assert_allclose(np.unwrap(p[:, 2]), np.pi-.1+.2*ts, atol=1e-12)

    def test_same_endpoints_different_inertial_motion(self):
        ts = np.arange(5) * .25
        pose = np.zeros((2, 3))
        imu = [[ImuSample(t, np.array([0., 0., w]), np.zeros(3))]
               for t, w in zip(ts[1:], [1., 1., -1., -1.], strict=True)]
        p = propagate(ts, [0, 4], pose, np.zeros((2, 2)), imu, np.zeros(3))
        np.testing.assert_allclose(p[:, 2], [0., .25, .5, .25, 0.], atol=1e-12)
