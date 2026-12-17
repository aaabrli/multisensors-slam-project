import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from track_vio.inertial_baseline import BaselineResult
from track_vio.experiments.experiment_output import score_run
from slam_platform import write_tum


class ExperimentOutputTest(unittest.TestCase):
    def test_irregular_samples_match_platform_and_log(self):
        # 中间一帧不在真值采样网格上，须按时间插值，不能逐行相减。
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            truth = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
            write_tum(folder / "gt.tum", np.arange(3.), truth)
            result = BaselineResult(np.array([0., 0.5, 1.]),
                                    np.array([[0., 0., 0.], [0.5, 3., 0.], [5., 0., 0.]]),
                                    np.zeros((3, 2)), np.zeros(3))
            log = folder / "experiments.csv"
            metrics, (times, error) = score_run(folder, folder, "test", result, 0., 0,
                                               "test", log=log)
            np.testing.assert_allclose(times, result.times)
            np.testing.assert_allclose(error, [0., 3., 4.])
            self.assertAlmostEqual(metrics.ate, np.sqrt(25 / 3))
            self.assertAlmostEqual(metrics.rpe, 4.)
            with log.open(encoding="utf-8-sig") as f:
                row, = csv.DictReader(f)
            self.assertAlmostEqual(float(row["ATE_m"]), metrics.ate, places=5)
