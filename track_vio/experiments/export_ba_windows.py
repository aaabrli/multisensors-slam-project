"""在独立进程中记录 B 的实际 BA 输入和输出，供 SciPy 复核。"""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from track_visual import bundle_adjustment as ba
from track_visual.visual_odometry import run_odometry


def export_windows(data):
    camera, odometry = run_odometry(data)
    windows = []

    original = ba.BatchEstimator

    class RecordedBA(original):
        def solve(self, iters=10, solver="schur"):
            ids = sorted(self.points)

            def state(problem):
                return np.concatenate([np.ravel(problem.poses[1:]),
                                       np.ravel([problem.points[i] for i in ids])]).tolist()

            initial = state(self)
            # 加长迭代的副本仅用于区分停止条件和模型差异，不传递到下一窗。
            extended = deepcopy(self)
            report = super().solve(iters, solver)
            extra = original.solve(extended, iters=50, solver=solver)
            between, pixels = [], []
            for factor in self.factors:
                a, b = factor.nodes
                if factor.kind == "between":
                    between.append([int(a), int(b), *factor.z.tolist()])
                elif factor.kind == "cam_px":
                    pixels.append([int(a), ids.index(b), *factor.z.tolist()])
            windows.append(dict(
                t=float(self.timestamps[0]), n=len(self.poses), anchor=self.poses[0].tolist(),
                initial=initial, solution=state(self), extended=state(extended),
                before=report.chi2_before, after=report.chi2_after, converged=bool(report.converged),
                extended_cost=extra.chi2_after, iterations=report.iters,
                between=between, pixels=pixels,
            ))
            return report

    with patch.object(ba, "BatchEstimator", RecordedBA):
        ba.local_bundle_adjustment(camera, odometry)
    return windows


if __name__ == "__main__":
    print(json.dumps(export_windows(Path("data/loop_seed0")), allow_nan=False))
