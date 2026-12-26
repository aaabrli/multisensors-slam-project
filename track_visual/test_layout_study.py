"""双圈与 E8 坐标和布点回归。"""
import unittest

import numpy as np

from .layout_study import (DATASETS, LAYOUTS, PROJECT, longest_gap, plan_coverage, rearrange,
                           evaluate_layout, load_sequence, prepare)
from .run_slam import run_slam


class LayoutTest(unittest.TestCase):
    def test_shapes(self):
        for dataset, folder in DATASETS.items():
            seq = load_sequence(PROJECT / "data" / folder)
            pts = seq.gt_map
            c = (pts.min(0) + pts.max(0)) / 2
            for key in LAYOUTS:
                if key == "coverage":
                    xy = plan_coverage(pts, seq.gt_poses[10::10])
                    dist = np.linalg.norm(xy[:, None] - xy, axis=2)
                    np.fill_diagonal(dist, np.inf)
                    self.assertGreaterEqual(dist.min(), 5)
                else:
                    xy = rearrange(pts, key, dataset)
                self.assertEqual(np.unique(xy, axis=0).shape, pts.shape)
                if key.startswith("angle"):
                    np.testing.assert_allclose(np.linalg.norm(xy-c, axis=1), np.linalg.norm(pts-c, axis=1))
                    self.assertFalse(np.allclose(xy, pts))
                if dataset == "loop":
                    self.assertTrue(np.all((xy >= 0) & (xy <= 50)))
            np.testing.assert_array_equal(rearrange(pts, "base", dataset), pts)

    def test_sparse_run(self):
        self.assertEqual(longest_gap([False, True, True, False, True]), 2)
        self.assertEqual(longest_gap([False, False]), 0)
        self.assertEqual(longest_gap([True, True, True]), 3)

    def test_loop_archive(self):
        path = PROJECT / "data" / DATASETS["loop"]
        seq = load_sequence(path)
        prepared = prepare(seq)
        stats, _, _, od, full = evaluate_layout(seq, prepared, seq.gt_map, prepared[-1], 0)
        ref = run_slam(path)
        np.testing.assert_array_equal(od.times, ref.times)
        np.testing.assert_allclose(full, ref.poses, atol=1e-9)
        self.assertEqual(stats["mapped"], 24)
        self.assertEqual(stats["loops"], len(ref.loop_edges))
