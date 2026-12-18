"""E1 附加：回环边的权重敏感性（节点先验 + 只在回环边优化）。

动机：E1-graph-ekf 用默认回环点噪声（sigma_p = sigma_range × loop_sigma_scale =
0.05 m）时，回环边比节点先验硬，优化器为满足这些边而把轨迹局部拉变形，ATE / RPE
都比纯 EKF 差。本脚本在同一条 EKF 轨迹上（只跑一次 EKF）扫 loop_sigma_scale，
看回环权重放到多大时位姿图不再改坏 EKF 轨迹。另外给一行「不放回环边」作对照：
有节点先验时它应当停在 EKF 解上（ATE 与 E1-ekf-nn 相同）。

用法（仓库根目录）：

  py -3 -B -m track_lidar.experiments.run_e1_graph_sweep
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track_lidar import platform_link  # noqa: E402,F401  平台路径由它装好

from track_lidar import pose_graph as pg  # noqa: E402
from track_lidar.config import LidarSlamConfig  # noqa: E402
from track_lidar.run_slam import (  # noqa: E402
    evaluate_result, load_data, refine_with_pose_graph, run_sequence,
)


def main(argv=None):
    p = argparse.ArgumentParser(description="E1：回环边权重敏感性")
    p.add_argument("--data", default="data/loop_seed0")
    p.add_argument("--scales", default="1,4,16,64")
    p.add_argument("--method", default="nn")
    args = p.parse_args(argv)

    seq = load_data(args.data)
    t0 = time.perf_counter()
    res = run_sequence(seq, mode="ekf", method=args.method)
    print(f"EKF（{args.method}）跑完：ATE {evaluate_result(res, None)['ate']:.6g}、"
          f"耗时 {time.perf_counter() - t0:.1f}s、关键帧 {len(res.estimator.keyframes)}")

    kf_times = np.array([kf.t for kf in res.estimator.keyframes], dtype=float)
    base_ev = evaluate_result(res, None)

    print("\n| 设置 | ATE [m] | RPE [m] | 地图误差 [m] | 回环边 | chi2 | 先验 chi2 | 耗时 [s] |")
    print("|---|---|---|---|---|---|---|---|")
    print(f"| 纯 EKF（不回环） | {base_ev['ate']:.6f} | {base_ev['rpe']:.6f} | "
          f"{base_ev['map_error']:.6f} | 0 | - | - | - |")

    cases = [("无回环边（有节点先验）", LidarSlamConfig().override(loop_max_edges=0))]
    for scale in (float(x) for x in args.scales.split(",") if x.strip()):
        cases.append((f"loop_sigma_scale={scale:g}",
                      LidarSlamConfig().override(loop_sigma_scale=scale)))

    for label, cfg in cases:
        t0 = time.perf_counter()
        info = refine_with_pose_graph(res.estimator, cfg, base="ekf")
        poses = pg.apply_corrections(res.times, res.poses, kf_times, info["delta"])
        ev = evaluate_result(dataclasses.replace(res, poses=poses), None)
        elapsed = time.perf_counter() - t0
        print(f"| {label} | {ev['ate']:.6f} | {ev['rpe']:.6f} | {ev['map_error']:.6f} | "
              f"{info['loops_kept']}/{info['loops']} | "
              f"{info['chi2_initial']:.1f}->{info['chi2_final']:.1f} | "
              f"{info['prior_chi2']:.1f} | {elapsed:.1f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
