from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from track_vio.visual_frontend import load_visual_tracks


class VisualFrontendAdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_visual_tracks(PROJECT / "data" / "loop_seed0")

    def test_preserves_camera_clock_empty_frames_and_all_observations(self):
        self.assertEqual(len(self.data.frames), 1856)
        self.assertEqual(self.data.observation_count, 5232)
        self.assertEqual(self.data.empty_frame_count, 20)
        self.assertAlmostEqual(self.data.frames[0].timestamp, 0.1)
        self.assertAlmostEqual(self.data.frames[-1].timestamp, 185.6)

    def test_frame_track_ids_are_one_to_one_and_reference_track_history(self):
        for frame in self.data.frames:
            self.assertEqual(len(frame.pixels), len(frame.track_ids))
            self.assertEqual(len(frame.track_ids), len(np.unique(frame.track_ids)))
            for track_id in frame.track_ids:
                self.assertIn(int(track_id), self.data.tracks)

    def test_track_history_matches_flat_frame_observations(self):
        by_event = {}
        for frame in self.data.frames:
            for track_id, pixel, event_index in zip(
                frame.track_ids,
                frame.pixels,
                frame.event_indices,
                strict=True,
            ):
                by_event[int(event_index)] = (frame.timestamp, int(track_id), pixel)

        track_observation_count = 0
        for track_id, observations in self.data.tracks.items():
            for observation in observations:
                timestamp, frame_track_id, pixel = by_event[observation.event_index]
                self.assertEqual(frame_track_id, track_id)
                self.assertAlmostEqual(timestamp, observation.timestamp)
                np.testing.assert_array_equal(pixel, observation.pixel)
                track_observation_count += 1
        self.assertEqual(track_observation_count, self.data.observation_count)


if __name__ == "__main__":
    unittest.main()
