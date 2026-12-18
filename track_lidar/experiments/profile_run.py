"""短跑剖面（A 线自查）：把序列截到前 --max-time 秒，跑一次估计并报耗时与指标。

用途：改完关联器或滤波器后，先用 20 秒的一段确认速度与精度没退化，再跑全序列。
用法（仓库根目录）：

  py -3 -m track_lidar.experiments.profile_run --method jcbb --max-time 20
  py -3 -m track_lidar.experiments.profile_run --method jcbb --max-time 20 --cprofile

注意：截断时事件、真值位姿与旁路关联数组必须同步截断；截断跑不评关联
（score_associations 要整条序列等长的 est ids），只报 ATE/RPE/地图误差。
"""
from __future__ import annotations

import argparse
import cProfile
import io
import pstats
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track_lidar import platform_link  # noqa: E402,F401  平台路径由它装好

from slam_platform.sequence import Sequence  # noqa: E402

from track_lidar.run_slam import evaluate_result, load_data, run_sequence  # noqa: E402


def truncate(seq: Sequence, t_max: float) -> Sequence:
    """按事件时间截断：事件、真值位姿、旁路关联数组同步截断，避免行号错位。"""
    keep_events = sum(1 for e in seq.events if e[0] <= t_max + 1e-9)
    keep_gt = max(2, sum(1 for t in seq.gt_times if t <= t_max + 1e-9))
    assoc = None
    if seq._associations is not None:
        assoc = seq._associations[:keep_events]
    return Sequence(
        seq.events[:keep_events],
        seq.gt_poses[:keep_gt],
        seq.gt_map,
        seq.gt_times[:keep_gt],
        seq.meta,
        assoc,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description="截断序列短跑：耗时与指标")
    p.add_argument("--data", default="data/loop_seed0")
    p.add_argument("--max-time", type=float, default=20.0)
    p.add_argument("--mode", default="ekf", choices=("odom", "ekf", "graph"))
    p.add_argument("--method", default="jcbb", choices=("nn", "jcbb"))
    p.add_argument("--sensors", default="wheel_odom,lidar_rb")
    p.add_argument("--cprofile", action="store_true", help="打印累计耗时前 12 名")
    args = p.parse_args(argv)

    seq = truncate(load_data(args.data), args.max_time)
    sensors = tuple(args.sensors.split(","))
    prof = cProfile.Profile() if args.cprofile else None
    t0 = time.perf_counter()
    if prof is not None:
        prof.enable()
    res = run_sequence(seq, mode=args.mode, method=args.method, sensors=sensors)
    if prof is not None:
        prof.disable()
    elapsed = time.perf_counter() - t0
    ev = evaluate_result(res, None)
    print(f"max_time={args.max_time:g}s events={len(seq.events)} mode={args.mode} "
          f"method={args.method} sensors={'+'.join(sensors)}")
    print(f"elapsed={elapsed:.2f}s ate={ev['ate']:.6g} rpe={ev['rpe']:.6g} "
          f"map_error={ev['map_error']:.6g} matched={ev['matched_landmarks']}")
    if prof is not None:
        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(12)
        print(buf.getvalue())


if __name__ == "__main__":
    main()
