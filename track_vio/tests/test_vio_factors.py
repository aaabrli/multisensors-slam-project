from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import load_sequence
from track_visual.camera_model import CameraModel
from track_vio.preintegration import PreintegratedImu
from track_vio.vio_factors import huber_block, imu_factor, numerical_jacobian, visual_factor


class VioFactorJacobianTest(unittest.TestCase):
    def test_huber_cost_and_gradient(self):
        # 与直接定义的 Huber 损失比较，同时检查径向与切向扰动。
        for x in ([0., 0.], [1., -2.], [3., 0.], [4., -3.], [-30., 40.]):
            with self.subTest(x=x):
                x = np.asarray(x)
                y, jac = huber_block(x, 3.)
                n = np.linalg.norm(x)
                cost = 0.5 * n**2 if n <= 3 else 3 * (n - 1.5)
                self.assertAlmostEqual(0.5 * (y @ y), cost)
                np.testing.assert_allclose(jac.T @ y, x if n <= 3 else 3 * x / n, atol=1e-10)
                numeric = numerical_jacobian(lambda z: huber_block(z, 3.)[0], x)
                np.testing.assert_allclose(jac, numeric, atol=2e-7, rtol=1e-7)

    def test_imu_factor_analytic_jacobians(self):
        covariance = np.eye(8)
        measurement = PreintegratedImu(
            dt=0.4,
            delta_p=np.array([0.39, 0.02]),
            delta_v=np.array([0.03, 0.08]),
            delta_theta=0.12,
            covariance=covariance,
            n_samples=40,
        )
        state_i = np.array([2.0, -1.0, 0.35, 0.8, -0.1])
        state_j = np.array([2.31, -0.91, 0.48, 0.75, 0.02])
        _, analytic_i, analytic_j = imu_factor(state_i, state_j, measurement)
        numeric_i = numerical_jacobian(lambda x: imu_factor(x, state_j, measurement)[0], state_i)
        numeric_j = numerical_jacobian(lambda x: imu_factor(state_i, x, measurement)[0], state_j)
        np.testing.assert_allclose(analytic_i, numeric_i, atol=2e-8, rtol=2e-7)
        np.testing.assert_allclose(analytic_j, numeric_j, atol=2e-8, rtol=2e-7)

    def test_visual_factor_analytic_jacobians(self):
        sequence = load_sequence(PROJECT / "data" / "loop_seed0_ideal")
        camera = CameraModel.from_meta(sequence.meta)
        state = np.array([8.0, 8.0, 0.08, 1.0, 0.0])
        point = np.array([16.0, 14.0])
        prediction = camera.project(state[:3], np.r_[point, camera.landmark_z])
        self.assertIsNotNone(prediction)
        pixel = prediction[:2] + np.array([0.2, -0.3])
        _, analytic_state, analytic_point = visual_factor(camera, state, point, pixel)
        numeric_state = numerical_jacobian(lambda x: visual_factor(camera, x, point, pixel)[0], state)
        numeric_point = numerical_jacobian(lambda x: visual_factor(camera, state, x, pixel)[0], point)
        np.testing.assert_allclose(analytic_state, numeric_state, atol=2e-7, rtol=2e-6)
        np.testing.assert_allclose(analytic_point, numeric_point, atol=2e-7, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
