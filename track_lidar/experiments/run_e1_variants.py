"""E1 回环选择设置的对照：同一 EKF 轨迹上换不同的回环边筛选参数。

用法（从仓库根执行）：
    py -3 -B -m track_lidar.experiments.run_e1_variants [--data data/loop_seed0]

目的：主线 EKF 已经很准（ATE 5.4 cm），回环边来自「关键帧局部路标点对齐」这一
较弱的信息源。这里量化「回环边少而准 / 多而乱」对最终轨迹的影响，为报告里的
失败案例与调参结论提供数字。估计器一律用 method='nn'（本序列上与 jcbb 同值）。
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .. import platform_link  # noqa: F401
from ..config import LidarSlamConfig
from ..run_slam import evaluate_result, run_sequence, load_data

VARIANTS = [
    ("no-loop", dict(loop_max_edges=0)),
    ("current", dict()),
    ("strict-8pt", dict(loop_min_shared=8, loop_min_spread=0.80, loop_max_rms=0.10,
                        loop_per_kf_max=2, loop_max_edges=40)),
    ("trust-ekf", dict(loop_sigma_scale=4.0)),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/loop_seed0")
    ap.add_argument("--method", default="nn", choices=("nn", "jcbb"))
    args = ap.parse_args(argv)

    seq = load_data(args.data, seed=0, sensors=("wheel_odom", "lidar_rb"))
    print(f"{'variant':<12} {'ATE_m':>9} {'RPE_m':>9} {'地图误差':>9} "
          f"{'loops':>6} {'保留':>5} {'裁剪':>5} {'chi2':>12} {'耗时_s':>8}")
    for name, kw in VARIANTS:
        cfg = LidarSlamConfig().override(method=args.method, **kw)
        res = run_sequence(seq, mode="graph", method=args.method, sensors=("wheel_odom", "lidar_rb"),
                           config=cfg)
        ev = evaluate_result(res, data_dir=args.data)
        pg = res.pose_graph or {}
        print(f"{name:<12} {ev['ate']:9.5f} {ev['rpe']:9.5f} {ev['map_error']:9.5f} "
              f"{int(pg.get('loops', 0)):6d} {int(pg.get('loops_kept', 0)):5d} "
              f"{int(pg.get('loops_pruned', 0)):5d} "
              f"{pg.get('chi2_final', float('nan')):12.1f} {res.elapsed_s:8.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
