from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import load_sequence
from track_vio.event_buffer import EventBuffer, build_frame_intervals, group_camera_frames


class EventBufferTest(unittest.TestCase):
    def test_t8_mixed_rates_priority_and_no_future_events(self):
        buffer = EventBuffer()
        buffer.push(0.10, "imu", "imu-1")
        buffer.push(0.20, "cam_px", "cam-2")
        buffer.push(0.20, "wheel_odom", "wheel-2")
        buffer.push(0.20, "imu", "imu-2")
        buffer.push(0.30, "imu", "imu-3")
        buffer.push(0.30, "cam_px", "cam-3")

        first = buffer.pop_until(0.20)
        self.assertEqual(
            [(event.t, event.sensor_id) for event in first],
            [
                (0.10, "imu"),
                (0.20, "imu"),
                (0.20, "wheel_odom"),
                (0.20, "cam_px"),
            ],
        )
        self.assertTrue(all(event.t <= 0.20 for event in first))
        self.assertEqual(len(buffer), 2)
        self.assertEqual(buffer.pop_until(0.299), [])
        self.assertEqual(
            [event.sensor_id for event in buffer.pop_until(0.30)],
            ["imu", "cam_px"],
        )

    def test_latest_before_and_interpolation(self):
        buffer = EventBuffer()
        buffer.push(0.0, "imu", np.array([0.0, 2.0]))
        buffer.push(1.0, "imu", np.array([2.0, 4.0]))
        self.assertIsNone(buffer.latest_before(-0.1, "imu"))
        self.assertEqual(buffer.latest_before(0.5, "imu").t, 0.0)
        np.testing.assert_allclose(buffer.interpolate(0.5, "imu", "nearest"), [0.0, 2.0])
        np.testing.assert_allclose(buffer.interpolate(0.5, "imu", "linear"), [1.0, 3.0])
        self.assertIsNone(buffer.interpolate(1.5, "imu", "linear"))

    def test_time_tolerance_and_monotonic_push(self):
        buffer = EventBuffer()
        buffer.push(0.1, "cam_px", 1.0)
        buffer.push(0.1 + 5e-10, "imu", 2.0)
        events = buffer.pop_until(0.1)
        self.assertEqual([event.sensor_id for event in events], ["imu", "cam_px"])
        with self.assertRaises(ValueError):
            buffer.push(0.05, "imu", 0.0)

    def test_rejects_unknown_interpolation_mode(self):
        buffer = EventBuffer()
        buffer.push(0.0, "imu", 1.0)
        with self.assertRaises(ValueError):
            buffer.interpolate(0.0, "imu", "cubic")

    def test_groups_pixels_and_uses_left_open_right_closed_imu_window(self):
        events = [
            (0.10, "imu", np.zeros(6)),
            (0.10, "cam_px", np.array([10.0, 20.0])),
            (0.10, "cam_px", np.array([30.0, 40.0])),
            (0.15, "imu", np.zeros(6)),
            (0.20, "imu", np.zeros(6)),
            (0.20, "cam_px", np.array([11.0, 21.0])),
        ]
        frames = group_camera_frames(events)
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].pixels.shape, (2, 2))
        intervals = build_frame_intervals(events)
        self.assertEqual(len(intervals), 1)
        self.assertEqual([sample.t for sample in intervals[0].imu], [0.15, 0.20])

    def test_shared_sequence_has_ten_imu_samples_in_first_camera_period(self):
        seq = load_sequence(PROJECT / "data" / "loop_seed0_ideal")
        intervals = build_frame_intervals(seq.events, initial_time=0.0)
        self.assertGreater(len(intervals), 100)
        self.assertAlmostEqual(intervals[0].dt, 0.1)
        self.assertEqual(len(intervals[0].imu), 10)
        for sample in intervals[0].imu:
            self.assertGreater(sample.t, intervals[0].left.t)
            self.assertLessEqual(sample.t, intervals[0].right.t)


if __name__ == "__main__":
    unittest.main()
