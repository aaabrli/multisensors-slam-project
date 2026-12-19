"""融合线的单元测试：雅可比、协方差正定、端点一致、更新与门限。

不依赖仿真序列，全部用手搭的小场景；场景里用的观测函数是平台自己的
`range_bearing` / `project_pixel`，所以测试同时核对了两边的约定。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

PROJECT = Path(__file__).resolve().parents[2]
for path in (str(PROJECT), str(PROJECT / "platform")):
    if path not in sys.path:
        sys.path.insert(0, path)

from slam_platform import propagate_unicycle, project_pixel, range_bearing  # noqa: E402
from slam_platform.spec import CAMERA, LANDMARK_Z  # noqa: E402
from track_vio.event_buffer import ImuSample  # noqa: E402
from track_vio.preintegration import ImuNoise  # noqa: E402

from track_fusion.ekf import FusionEkf  # noqa: E402
from track_fusion.models import (body_velocity, pixel_model, pose_from_state, propagate_arc,
                                 range_bearing_model, rotation, wheel_longitudinal_model,
                                 world_velocity)  # noqa: E402


def build_filter(landmarks, **kwargs):
    """按路标真值建一个滤波器，状态里为每个路标留两块。"""
    ids = list(range(len(landmarks)))
    ekf = FusionEkf(np.array([0.0, 0.0, 0.0]), ids, landmark_z=LANDMARK_Z, camera=CAMERA, **kwargs)
    return ekf, np.asarray(landmarks, dtype=float)


class ModelTest(unittest.TestCase):
    def test_range_bearing_matches_platform(self):
        pose = np.array([0.4, -0.7, 0.9])
        point = np.array([3.0, 2.0])
        value, _ = range_bearing_model(np.array([pose[0], pose[1], 0.0, 0.0, pose[2]]), point)
        assert_allclose(value, range_bearing(pose, point), rtol=1e-12, atol=1e-12)

    def test_range_bearing_jacobian_matches_finite_difference(self):
        state = np.array([1.0, -2.0, 0.5, -0.3, 0.4])
        point = np.array([4.0, 3.0])
        _, jacobian = range_bearing_model(state, point)
        step = 1e-6
        numeric = np.zeros((2, 7))
        for index in range(5):
            up, down = state.copy(), state.copy()
            up[index] += step
            down[index] -= step
            numeric[:, index] = (range_bearing_model(up, point)[0]
                                 - range_bearing_model(down, point)[0]) / (2 * step)
        for index in range(2):
            up, down = point.copy(), point.copy()
            up[index] += step
            down[index] -= step
            numeric[:, 5 + index] = (range_bearing_model(state, up)[0]
                                     - range_bearing_model(state, down)[0]) / (2 * step)
        assert_allclose(jacobian, numeric, rtol=1e-5, atol=1e-8)

    def test_pixel_jacobian_matches_finite_difference(self):
        state = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
        point = np.array([6.0, 1.0])
        predicted, jacobian = pixel_model(state, point, landmark_z=LANDMARK_Z, camera=CAMERA,
                                          step_xy=1e-6, step_theta=1e-8)
        self.assertIsNotNone(predicted)
        assert_allclose(predicted[:2], project_pixel(pose_from_state(state), point, LANDMARK_Z, CAMERA)[:2],
                        rtol=1e-9, atol=1e-9)
        step = 1e-6
        numeric = np.zeros((2, 7))
        for index in range(5):
            up, down = state.copy(), state.copy()
            up[index] += step
            down[index] -= step
            for row, shift in ((0, up), (1, down)):
                pass
            numeric[:, index] = (np.asarray(pixel_model(up, point, landmark_z=LANDMARK_Z,
                                                        camera=CAMERA, step_xy=step)[0])
                                 - np.asarray(pixel_model(down, point, landmark_z=LANDMARK_Z,
                                                          camera=CAMERA, step_xy=step)[0])) / (2 * step)
        for index in range(2):
            up, down = point.copy(), point.copy()
            up[index] += step
            down[index] -= step
            numeric[:, 5 + index] = (np.asarray(pixel_model(state, up, landmark_z=LANDMARK_Z,
                                                            camera=CAMERA, step_xy=step)[0])
                                     - np.asarray(pixel_model(state, down, landmark_z=LANDMARK_Z,
                                                              camera=CAMERA, step_xy=step)[0])) / (2 * step)
        assert_allclose(jacobian, numeric, rtol=1e-4, atol=1e-6)

    def test_outside_field_of_view_returns_none(self):
        state = np.array([0.0, 0.0, 0.0, 1.0, 0.0])
        point = np.array([-4.0, 0.5])  # 在机体后方
        predicted, jacobian = pixel_model(state, point, landmark_z=LANDMARK_Z, camera=CAMERA)
        self.assertIsNone(predicted)
        self.assertIsNone(jacobian)

    def test_wheel_longitudinal_jacobian(self):
        state = np.array([0.0, 0.0, 1.2, -0.4, 0.7])
        value, jacobian = wheel_longitudinal_model(state)
        self.assertAlmostEqual(value, body_velocity(state)[0])
        step = 1e-6
        numeric = np.zeros(5)
        for index in range(5):
            up, down = state.copy(), state.copy()
            up[index] += step
            down[index] -= step
            numeric[index] = (wheel_longitudinal_model(up)[0] - wheel_longitudinal_model(down)[0]) / (2 * step)
        assert_allclose(jacobian, numeric, rtol=1e-6, atol=1e-9)

    def test_velocity_frames_are_consistent(self):
        state = np.array([1.0, 2.0, 0.6, 0.8, 0.5])
        assert_allclose(world_velocity(state), state[2:4], rtol=1e-12, atol=1e-12)
        assert_allclose(body_velocity(state), rotation(state[4]).T @ world_velocity(state),
                        rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(body_velocity(state))),
                               float(np.linalg.norm(world_velocity(state))), places=12)

    def test_arc_matches_platform(self):
        pose = np.array([0.3, -1.2, 0.7])
        for delta_s, delta_theta in ((0.01, 0.0), (0.01, 0.1), (0.02, -0.3), (0.005, 0.4)):
            assert_allclose(propagate_arc(pose, delta_s, delta_theta),
                            propagate_unicycle(pose, delta_s, delta_theta), rtol=1e-11, atol=1e-11)


class FusionEkfTest(unittest.TestCase):
    def test_covariance_stays_positive_definite(self):
        """轮速预测的协方差必须是半正定；以前手写交叉项会让 P 失去正定。"""
        ekf, _ = build_filter([[3.0, 1.0]], sigma_wheel_trans=0.005, sigma_wheel_rot=0.002)
        ekf.initialize_landmark(0, np.array([3.0, 1.0]), sigma=0.5)
        for _ in range(20):
            ekf.predict_wheel(0.01, 0.02, 0.01)
            self.assertGreater(float(np.linalg.eigvalsh(ekf.P).min()), 0.0)

    def test_wheel_prediction_matches_exact_arc(self):
        ekf, _ = build_filter([[4.0, 2.0]], sigma_wheel_trans=0.0, sigma_wheel_rot=0.0)
        exact = np.array([0.0, 0.0, 0.0])
        for delta_s, delta_theta in ((0.01, 0.0), (0.01, 0.05), (0.02, -0.02), (0.02, 0.1)):
            ekf.predict_wheel(delta_s, delta_theta, 0.01)
            exact = propagate_unicycle(exact, delta_s, delta_theta)
            assert_allclose(ekf.pose, exact, rtol=1e-12, atol=1e-12)

    def test_initialize_landmark_sets_block(self):
        ekf, _ = build_filter([[1.0, 2.0], [3.0, -1.0]])
        ekf.initialize_landmark(1, [3.0, -1.0], sigma=0.4)
        assert_allclose(ekf.landmark_xy(1), [3.0, -1.0], rtol=1e-12)
        self.assertAlmostEqual(ekf.landmark_sigma_xy(1), 0.4, places=12)
        self.assertIn(1, ekf.initialized)
        self.assertNotIn(0, ekf.initialized)
        with self.assertRaises(KeyError):
            ekf.landmark_xy(7)

    def test_gate_rejects_outlier_and_keeps_state(self):
        ekf, landmarks = build_filter([[4.0, 0.0]], landmark_sigma=1.0)
        ekf.initialize_landmark(0, landmarks[0], sigma=0.1)
        accepted, distance = ekf.update_range_bearing(0, np.array(range_bearing(ekf.pose, landmarks[0])))
        self.assertTrue(accepted)
        self.assertLess(distance, 1.0)
        before = ekf.x.copy()
        accepted, distance = ekf.update_range_bearing(0, np.array([9.0, 0.5]))
        self.assertFalse(accepted)
        self.assertGreater(distance, 25.0)
        assert_array_equal(ekf.x, before)

    def test_range_bearing_update_pulls_landmark_to_truth(self):
        ekf, landmarks = build_filter([[5.0, 0.5]], sigma_range=0.05, sigma_bearing=0.01)
        ekf.initialize_landmark(0, np.array([4.0, 0.0]), sigma=1.0)
        measurement = np.array(range_bearing(ekf.pose, landmarks[0]))
        for _ in range(5):
            ekf.update_range_bearing(0, measurement)
        self.assertLess(float(np.linalg.norm(ekf.landmark_xy(0) - landmarks[0])), 0.4)

    def test_pixel_update_pulls_landmark_to_truth(self):
        ekf, landmarks = build_filter([[6.0, 1.0]], sigma_pixel=0.5)
        ekf.initialize_landmark(0, np.array([5.4, 1.0]), sigma=1.0)
        measurement = np.asarray(project_pixel(ekf.pose, landmarks[0], LANDMARK_Z, CAMERA))[:2]
        for _ in range(6):
            ekf.update_pixel(0, measurement)
        self.assertLess(float(np.linalg.norm(ekf.landmark_xy(0) - landmarks[0])), 0.6)

    def test_bearing_behind_is_not_rejected(self):
        """方位在 ±pi 附近时新息必须折到 (-pi, pi]，否则会被门限误拒。"""
        ekf, landmarks = build_filter([[-6.0, 0.0]])
        ekf.initialize_landmark(0, landmarks[0], sigma=0.2)
        measurement = np.array(range_bearing(ekf.pose, landmarks[0]))
        accepted, _ = ekf.update_range_bearing(0, measurement)
        self.assertTrue(accepted)

    def test_wheel_speed_update_moves_velocity(self):
        ekf, _ = build_filter([[3.0, 0.0]], initial_speed=0.5, sigma_wheel_trans=0.005)
        for _ in range(3):
            ekf.update_wheel_speed(0.01, 0.01)
        self.assertLess(abs(float(body_velocity(ekf.x)[0]) - 1.0), 0.25)

    def test_inertial_prediction_turns_by_gyro(self):
        ekf, _ = build_filter([[6.0, 0.0]], imu_noise=ImuNoise(sigma_gyro=0.005, sigma_accel=0.05),
                              initial_speed=1.0)
        before = float(ekf.pose[2])
        samples = [ImuSample(t=0.01 * index, gyro=np.array([0.0, 0.0, 0.2]),
                             accel=np.array([0.0, 0.2, 9.81])) for index in range(1, 11)]
        ekf.predict_inertial(samples, start_time=0.0, end_time=0.1)
        self.assertAlmostEqual(float(ekf.pose[2]) - before, 0.02, places=6)

    def test_small_scene_converges(self):
        """手搭的直线场景：60 步轮速 + 3 个路标的距离方位，位姿应贴住真值。"""
        landmarks = np.array([[4.0, 2.0], [8.0, -1.0], [2.0, -3.0]])
        ekf, _ = build_filter(landmarks, sigma_wheel_trans=0.001, sigma_wheel_rot=0.001,
                              sigma_range=0.02, sigma_bearing=0.005, landmark_sigma=1.0)
        truth = np.array([0.0, 0.0, 0.0])
        for step in range(80):
            ekf.predict_wheel(0.02, 0.0, 0.01)
            truth = propagate_unicycle(truth, 0.02, 0.0)
            for index, point in enumerate(landmarks):
                measurement = np.array(range_bearing(truth, point))
                if index not in ekf.initialized:
                    ekf.initialize_landmark(index, point + np.array([0.3, -0.2]), sigma=0.5)
                    continue
                ekf.update_range_bearing(index, measurement)
        self.assertLess(float(np.linalg.norm(ekf.pose[:2] - truth[:2])), 0.05)
        for index, point in enumerate(landmarks):
            self.assertLess(float(np.linalg.norm(ekf.landmark_xy(index) - point)), 0.15)


if __name__ == "__main__":
    unittest.main()
