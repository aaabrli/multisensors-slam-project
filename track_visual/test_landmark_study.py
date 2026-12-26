"""E8 绘图视野、评估与端到端回归。"""
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .landmark_study import DATA, layout, noise_field, run, score_map
from .run_slam import run_slam
from app_gui import load_view


class LandmarkStudyTest(unittest.TestCase):
    def test_both_views(self):
        for directory in (None, DATA):
            v = load_view(data_dir=directory)
            lo, hi = v["bounds"]
            for xy in (v["map"], v["poses"][:, :2]):
                self.assertTrue(((lo < xy) & (xy < hi)).all())
            if directory is None:
                np.testing.assert_allclose([lo, hi], [[-1, -1], [51, 51]])
            else:
                self.assertEqual(len(v["map"]), 15)
                self.assertFalse(v["rectangular"])
                np.testing.assert_array_equal(layout(v["map"], 8), v["map"])
                for s in (7, 9, 10):
                    self.assertAlmostEqual(np.linalg.norm(np.diff(layout(v["map"], s)[:2], axis=0)), s)

    def test_paired_noise(self):
        visible = np.array([[True, False, True], [False, True, False]])
        field = noise_field(visible, 3, 1.0)
        np.testing.assert_array_equal(field, noise_field(visible, 3, 1.0))
        self.assertFalse(np.array_equal(field, noise_field(visible, 4, 1.0)))
        self.assertTrue(np.isfinite(field).all())

    def test_score_weights_ids_and_counts_unmatched(self):
        labels = np.array([0, 0, 1, 0, 1])
        tracks = {i: [SimpleNamespace(event_index=j) for j in ix]
                  for i, ix in enumerate([[0], [1], [2], [3, 4]])}
        points = dict(enumerate(np.array([[1, 0], [3, 0], [5, 0], [7, 0]])))
        stats, _, rms = score_map(points, tracks, labels, np.array([[0, 0], [5, 0], [6, 0]]))
        np.testing.assert_allclose(rms, [np.sqrt(5), 0, np.nan])
        self.assertAlmostEqual(stats["map_rmse_m"], np.sqrt(2.5))
        self.assertEqual((stats["mapped"], stats["ambiguous"], stats["within_2m"]), (2, 1, 1))

    def test_archive_matches_standard_slam(self):
        outputs = {}
        with patch("track_visual.landmark_study.write_csv",
                   side_effect=lambda path, rows: outputs.update({path.name: rows})):
            result = run((8, 0, Path(".")))
        ref = run_slam(DATA)
        traj = outputs["trajectory.csv"]
        np.testing.assert_array_equal([p["t"] for p in traj], ref.times)
        np.testing.assert_allclose([[p["x"], p["y"]] for p in traj], ref.poses[:, :2], atol=1e-9)
        self.assertEqual(result["loops"], len(ref.loop_edges))
        self.assertEqual(result["fragments"], len(ref.landmarks))
        self.assertEqual(result["mapped"], 15)
