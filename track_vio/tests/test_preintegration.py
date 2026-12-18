from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from track_vio.event_buffer import ImuSample
from track_vio.inertial_baseline import estimate_inertial
from track_vio.preintegration import ImuNoise, preintegrate


def samples(value, n=10, dt=0.01):
    value = np.asarray(value, dtype=float)
    return [ImuSample((i + 1) * dt, value[:3], value[3:]) for i in range(n)]


class PreintegrationTest(unittest.TestCase):
    def test_straight_constant_acceleration(self):
        data = samples([0.0, 0.0, 0.0, 2.0, 0.0, 9.81])
        pim = preintegrate(data, start_time=0.0, end_time=0.1)
        np.testing.assert_allclose(pim.delta_v, [0.2, 0.0], atol=1e-12)
        np.testing.assert_allclose(pim.delta_p, [0.01, 0.0], atol=1e-12)
        self.assertAlmostEqual(pim.delta_theta, 0.0)

    def test_constant_yaw_rate_and_bias_compensation(self):
        data = samples([0.0, 0.0, 0.6, 0.0, 0.0, 9.81])
        pim = preintegrate(data, start_time=0.0, end_time=0.1, gyro_bias=0.1)
        self.assertAlmostEqual(pim.delta_theta, 0.05, places=12)

    def test_covariance_is_symmetric_positive_semidefinite(self):
        data = samples([0.0, 0.0, 0.5, 0.0, 0.5, 9.81])
        pim = preintegrate(
            data,
            start_time=0.0,
            end_time=0.1,
            noise=ImuNoise(0.005, 0.05, 1e-4, 1e-3),
        )
        np.testing.assert_allclose(pim.covariance, pim.covariance.T, atol=1e-15)
        self.assertGreaterEqual(float(np.min(np.linalg.eigvalsh(pim.covariance))), -1e-15)
        self.assertGreater(float(np.trace(pim.covariance)), 0.0)

    def test_ideal_shared_sequence_reconstructs_trajectory(self):
        result, seq = estimate_inertial(
            PROJECT / "data" / "loop_seed0_ideal",
            initial_speed=1.0,
        )
        gt_xy = np.column_stack(
            [
                np.interp(result.times, seq.gt_times, seq.gt_poses[:, 0]),
                np.interp(result.times, seq.gt_times, seq.gt_poses[:, 1]),
            ]
        )
        error = np.linalg.norm(result.poses[:, :2] - gt_xy, axis=1)
        self.assertLess(float(np.sqrt(np.mean(error * error))), 1e-3)


if __name__ == "__main__":
    unittest.main()
