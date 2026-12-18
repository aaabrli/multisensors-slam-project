"""E2：单门限（NN）与联合相容（JCBB）关联的对照 + JCBB 分支上限敏感性。

背景：主序列（data/loop_seed0）每帧激光可见路标可达 20 个以上，5 Hz 扫描里
一次要同时关联几十条量测。默认 `jcbb_branch_limit=4000` 会在第一层就超限，
`JCBBAssociator` 于是对每条量测降级成 NN（`stats['fallback']` 等于激光量测数）。

后来加了两处改动：搜索前用基数界限剪枝（`depth_max`），默认
`jcbb_max_depth=5` 又把每帧最多联合配对数压到 5 —— 全序列实测 matched 正好
≈5 条/帧、其余量测判成 rejected。所以本脚本对同一段截断序列扫
`--depths`（联合配对数上限）与 `--gates`（联合门限），报告 ATE / RPE / 地图
误差 / fallback 数 / 耗时，用来看联合搜索真正跑起来之后与 NN 的差别。

用法（仓库根目录）：

  py -3 -B -m track_lidar.experiments.run_e2_jcbb
  py -3 -B -m track_lidar.experiments.run_e2_jcbb --max-time 60
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track_lidar import platform_link  # noqa: E402,F401  平台路径由它装好

from track_lidar.config import LidarSlamConfig  # noqa: E402
from track_lidar.run_slam import evaluate_result, load_data, run_sequence  # noqa: E402
from track_lidar.experiments.profile_run import truncate  # noqa: E402


def scan_sizes(seq) -> tuple[int, float, int]:
    """每帧激光的量测条数统计（按时间戳分组）：帧数、最大帧量测数、平均帧量测数。"""
    counts: dict[float, int] = {}
    for t, sensor, _z in seq.events:
        if sensor == "lidar_rb":
            counts[t] = counts.get(t, 0) + 1
    if not counts:
        return 0, 0.0, 0
    vals = list(counts.values())
    return len(vals), max(vals), sum(vals)


def main(argv=None):
    p = argparse.ArgumentParser(description="E2：NN 与 JCBB 对照 + 分支上限敏感性")
    p.add_argument("--data", default="data/loop_seed0")
    p.add_argument("--max-time", type=float, default=20.0)
    p.add_argument("--depths", default="5,8,12",
                   help="试的 jcbb_max_depth（每帧最多联合配对数），逗号分隔")
    p.add_argument("--gates", default="0.99",
                   help="试的 jcbb_gate_level，逗号分隔")
    p.add_argument("--limit", type=int, default=20000,
                   help="JCBB 分支上限 jcbb_branch_limit（超过就降级成 NN）")
    args = p.parse_args(argv)

    seq = truncate(load_data(args.data), args.max_time)
    n_scans, max_meas, total_meas = scan_sizes(seq)
    print(f"截到 {args.max_time:g}s：激光 {n_scans} 帧、最多 {max_meas} 条/帧、"
          f"共 {total_meas} 条量测")

    cases = [("nn", "单门限 NN（无联合搜索）", None, {})]
    for depth in (int(x) for x in args.depths.split(",") if x.strip()):
        for gate in (float(x) for x in args.gates.split(",") if x.strip()):
            cases.append(("jcbb", f"JCBB depth={depth} gate={gate}", None,
                          {"jcbb_max_depth": depth, "jcbb_branch_limit": args.limit,
                           "jcbb_gate_level": gate}))

    print("\n| 设置 | ATE [m] | RPE [m] | 地图误差 [m] | 匹配路标 | fallback | 耗时 [s] |")
    print("|---|---|---|---|---|---|---|")
    rows = []
    for method, label, limit, overrides in cases:
        cfg = LidarSlamConfig()
        if limit is not None:
            cfg = cfg.override(jcbb_branch_limit=limit)
        if overrides:
            cfg = cfg.override(**overrides)
        t0 = time.perf_counter()
        res = run_sequence(seq, mode="ekf", method=method, config=cfg)
        elapsed = time.perf_counter() - t0
        ev = evaluate_result(res, None)
        fb = int(res.stats.get("fallback", 0))
        rows.append((label, ev, fb, elapsed))
        print(f"| {label} | {ev['ate']:.4f} | {ev['rpe']:.4f} | {ev['map_error']:.4f} | "
              f"{ev['matched_landmarks']}/24 | {fb}/{total_meas} | {elapsed:.1f} |")

    if rows:
        base = rows[0][1]
        print(f"\nNN 基线：ATE {base['ate']:.6g} / RPE {base['rpe']:.6g}；"
              "fallback 非 0 说明该设置下 JCBB 退化成 NN。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
