"""前端测试。真实标签、地图和位姿仅用于独立几何核对。"""

from dataclasses import replace
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from .camera_data import CameraFrame, PROJECT, group_camera_frames, load_camera_frames
from .camera_model import CameraModel
from .feature_tracker import FeatureTracker, match_pixels
from slam_platform import backproject_pixel, load_associations, load_sequence, project_pixel


def make_frame(t, points, indices):
    return CameraFrame(t, np.array(points, dtype=float).reshape(-1, 2), np.array(indices, dtype=int))


def difference(function, x, step):
    # 中心差分：每次只改变一个分量。
    shifts = np.eye(len(x)) * step
    return np.column_stack([(function(x + dx) - function(x - dx)) / (2 * step) for dx in shifts])


def track_links(frames):
    tracker = FeatureTracker()
    links = set()
    for previous, frame in zip([None, *frames[:-1]], frames, strict=True):
        step = tracker.update(frame)
        if previous is not None:
            links.update((int(previous.event_indices[i]), int(frame.event_indices[j])) for i, j in step.matches)
    return links, tracker.tracks


class CameraDataTest(unittest.TestCase):
    def test_time_grid_empty_frames_and_indices(self):
        events = [(2.1, "imu", [1]), (2.1 + 1e-10, "cam_px", [3, 4]),
                  (2.1, "cam_px", [7, 8]), (2.3, "cam_px", [9, 1])]
        frames = group_camera_frames(events, t0=2.0, rate_hz=10, end_time=2.4)
        assert_allclose([frame.timestamp for frame in frames], [2.1, 2.2, 2.3, 2.4])
        assert_array_equal(frames[0].event_indices, [1, 2])
        assert_array_equal(frames[0].pixels, [[3, 4], [7, 8]])
        self.assertEqual(frames[1].pixels.shape, (0, 2))
        self.assertEqual(frames[-1].event_indices.shape, (0,))

    def test_reject_off_grid(self):
        with self.assertRaises(ValueError):
            group_camera_frames([(0.11, "cam_px", [1, 2])], t0=0, rate_hz=10, end_time=0.2)


class CameraGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = PROJECT / "data" / "loop_seed0_ideal"
        cls.sequence = load_sequence(cls.directory)
        cls.camera = CameraModel.from_meta(cls.sequence.meta)

    def test_constructed_projection_and_round_trip(self):
        camera = replace(self.camera, R_bc=np.eye(3), t_bc=np.array([0.3, -0.2, 0.4]),
                         fx=310, fy=220, landmark_z=5.4)
        pose = np.array([2.0, -1.0, np.pi / 2])
        point_w = np.array([3.2, 0.3, 5.4])
        assert_allclose(camera.world_to_camera(pose, point_w), [1, -1, 5])
        assert_allclose(camera.camera_to_world(pose, [1, -1, 5]), point_w)
        projection = [camera.cx + 62, camera.cy - 44, 5]
        assert_allclose(camera.project(pose, point_w), projection)
        assert_allclose(camera.pixel_to_camera_ray(projection[:2]), [0.2, -0.2, 1.0])
        self.assertAlmostEqual(np.linalg.norm(camera.pixel_to_camera_ray(projection[:2], unit=True)), 1.)
        assert_allclose(camera.pixel_covariance(), np.eye(2) * camera.sigma_px**2)
        assert_allclose(camera.backproject_plane(pose, projection[:2]), point_w)
        assert_allclose(camera.residual(pose, point_w, np.array(projection[:2]) + [2, -3]), [2, -3])

    def test_unobservable_geometry(self):
        camera = self.camera
        pose = np.zeros(3)
        self.assertIsNone(camera.project(pose, [-1, 0, 1.2]))
        self.assertIsNone(camera.project(pose, [30, 0, 1.2]))
        self.assertIsNone(camera.project(pose, [1, 5, 1.2]))
        self.assertIsNone(camera.backproject_plane(pose, [camera.cx, camera.cy]))
        self.assertIsNone(camera.backproject_plane(pose, [camera.cx, camera.cy + 1]))

    def test_analytic_jacobian(self):
        rng = np.random.default_rng(28)
        max_difference = 0.0
        for camera in (self.camera, replace(self.camera, R_bc=np.eye(3))):
            for _ in range(20):
                pose = rng.uniform([-10, -10, -np.pi], [10, 10, np.pi])
                point = camera.camera_to_world(pose, rng.uniform([-1, -1, 3], [1, 1, 10]))
                pixel = np.array([401.0, 278.0])
                jacobians = camera.jacobian(pose, point)
                numerical = (difference(lambda p: camera.residual(p, point, pixel), pose, 1e-5),
                             difference(lambda q: camera.residual(pose, q, pixel), point, 1e-5))
                for analytic, numeric in zip(jacobians, numerical, strict=True):
                    assert_allclose(analytic, numeric, atol=1e-7, rtol=1e-6)
                    max_difference = max(max_difference, float(np.max(np.abs(analytic - numeric))))
        print(f"Jacobian max absolute difference: {max_difference:.3e}")

    def test_ideal_observations_against_platform(self):
        seq = self.sequence
        camera, frames = load_camera_frames(self.directory)
        labels = load_associations(self.directory)
        pixel_error = depth_error = plane_error = 0.0
        checked = 0
        for frame in frames:
            index = np.searchsorted(seq.gt_times, frame.timestamp - 1e-9)
            self.assertAlmostEqual(seq.gt_times[index], frame.timestamp, places=9)
            pose = seq.gt_poses[index]
            for uv, event_index in zip(frame.pixels, frame.event_indices, strict=True):
                point = np.r_[seq.gt_map[labels[event_index]], camera.landmark_z]
                reference = project_pixel(pose, point[:2], camera.landmark_z)
                predicted = camera.project(pose, point)
                back = camera.backproject_plane(pose, uv)
                reference_back = backproject_pixel(pose, *uv, camera.landmark_z)
                pixel_error = max(pixel_error, float(np.max(np.abs(predicted[:2] - uv))))
                depth_error = max(depth_error, float(np.max(np.abs(predicted - reference))))
                plane_error = max(plane_error, float(np.max(np.abs(back[:2] - reference_back))),
                                  float(np.max(np.abs(back - point))))
                checked += 1
        self.assertGreater(checked, 0)
        self.assertLess(max(pixel_error, depth_error, plane_error), 1e-9)
        print(f"Ideal geometry: n={checked}, pixel={pixel_error:.3e}, "
              f"projection platform delta={depth_error:.3e}, plane={plane_error:.3e}")


class FeatureTrackingTest(unittest.TestCase):
    def test_one_to_one_gate_and_non_global_assignment(self):
        prev = np.array([[0.0, 0.0], [3.0, 0.0], [20.0, 20.0]])
        curr = np.array([[1.0, 0.0], [-2.0, 0.0], [100.0, 100.0]])
        assert_array_equal(match_pixels(prev, curr, 2.0), [[0, 0]])
        self.assertEqual(match_pixels(prev, curr, 0.5).shape, (0, 2))
        self.assertEqual(match_pixels(prev, np.empty((0, 2)), 2.0).shape, (0, 2))

    def test_history_new_lost_empty_and_reappearance(self):
        tracker = FeatureTracker(max_distance_px=3)
        first = tracker.update(make_frame(0.1, [[5, 4], [20, 20]], [1, 2]))
        second = tracker.update(make_frame(0.2, [[80, 80], [6, 4]], [3, 4]))
        assert_array_equal(second.matches, [[0, 1]])
        assert_array_equal(second.lost_ids, [first.track_ids[1]])
        self.assertEqual(second.track_ids[1], first.track_ids[0])
        self.assertEqual([o.event_index for o in tracker.tracks[0]], [1, 4])
        empty = tracker.update(make_frame(0.3, [], []))
        self.assertEqual(set(empty.lost_ids), set(second.track_ids))
        recovered = tracker.update(make_frame(0.4, [[6, 4]], [5]))
        self.assertEqual(recovered.matches.shape, (0, 2))
        self.assertNotIn(recovered.track_ids[0], first.track_ids)
        with self.assertRaises(ValueError):
            tracker.update(make_frame(0.4, [], []))

    def test_geometric_tie_break_is_order_independent(self):
        frames = [make_frame(0.1, [[-1, 0], [1, 0]], [10, 11]),
                  make_frame(0.2, [[0, -1], [0, 1]], [12, 13])]
        reversed_frames = [make_frame(f.timestamp, f.pixels[::-1], f.event_indices[::-1]) for f in frames]
        self.assertEqual(track_links(frames)[0], track_links(reversed_frames)[0])

    def test_both_sequences_with_randomly_permuted_observations(self):
        rng = np.random.default_rng(18)
        for name in ("loop_seed0_ideal", "loop_seed0"):
            with self.subTest(sequence=name):
                directory = PROJECT / "data" / name
                _, frames = load_camera_frames(directory)
                seq = load_sequence(directory)
                expected = [i for i, event in enumerate(seq.events) if event[1] == "cam_px"]
                assert_array_equal(np.concatenate([frame.event_indices for frame in frames]), expected)
                shuffled = []
                for frame in frames:
                    order = rng.permutation(len(frame.pixels))
                    shuffled.append(make_frame(frame.timestamp, frame.pixels[order], frame.event_indices[order]))
                links, tracks = track_links(frames)
                shuffled_links, shuffled_tracks = track_links(shuffled)
                self.assertGreater(len(links), 0)
                self.assertEqual(links, shuffled_links)
                self.assertEqual(
                    {tid: [o.event_index for o in obs] for tid, obs in tracks.items()},
                    {tid: [o.event_index for o in obs] for tid, obs in shuffled_tracks.items()},
                )


if __name__ == "__main__":
    unittest.main()
