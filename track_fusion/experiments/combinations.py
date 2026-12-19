"""P1 传感器边际增益矩阵：把运动源与外部观测当开关，在仿真序列上跑组合。

用法（仓库根目录）：

    py -3 -B -m track_fusion.experiments.combinations --no-log
    py -3 -B -m track_fusion.experiments.combinations --seeds 0,1,2
    py -3 -B -m track_fusion.experiments.combinations --data data/semi_viral_eee03 --label P1semi

- 组合 = 运动源（轮速 / IMU）× 外部观测（激光 / 相机），共 10 组，含只有轮速的基线。
- seed=0 用三人共用的 `data/loop_seed0`；seed 1、2 的序列用平台 `generate_sequence`
  现生成到 `data/loop_seed1`、`data/loop_seed2`，只有噪声实现不同。
- 评分统一走 `slam_platform.evaluate_poses`，不做轨迹对齐；路标 id 直接用仿真事件
  携带的真值 id（关联问题留在 A 线的 E2），所以这里的数字只回答「传感器组合的边际增益」。
- 边际增益 = 同一基准下「加上某个传感器」后 ATE 的减少量；负值表示加它反而变差。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import (append_experiment, evaluate_poses, generate_sequence,  # noqa: E402
                           load_associations, load_sequence, save_sequence, write_tum)

from track_fusion.run_fusion import map_rms, parse_sensors, resolve_initial_speed, run_sequence  # noqa: E402

SENSOR_ORDER = ("wheel", "imu", "lidar", "camera")

COMBINATIONS = (
    ("wheel", ("wheel",)),
    ("wheel+lidar", ("wheel", "lidar")),
    ("wheel+camera", ("wheel", "camera")),
    ("wheel+lidar+camera", ("wheel", "lidar", "camera")),
    ("imu+lidar", ("imu", "lidar")),
    ("imu+camera", ("imu", "camera")),
    ("imu+lidar+camera", ("imu", "lidar", "camera")),
    ("wheel+imu+lidar", ("wheel", "imu", "lidar")),
    ("wheel+imu+camera", ("wheel", "imu", "camera")),
    ("wheel+imu+lidar+camera", ("wheel", "imu", "lidar", "camera")),
)


def canonical(sensors) -> str:
    return "+".join(sorted(sensors, key=SENSOR_ORDER.index))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="P1 传感器边际增益矩阵")
    parser.add_argument("--root", default=str(PROJECT / "data"))
    parser.add_argument("--seeds", default="0", help="逗号分隔的种子，例 0,1,2")
    parser.add_argument("--data", default=None,
                        help="直接指定一条序列目录（例 data/semi_viral_eee03），此时只有这一个口径")
    parser.add_argument("--label", default="P1", help="实验表行的前缀，例 P1semi")
    parser.add_argument("--csv", default=str(PROJECT / "log" / "experiments.csv"))
    parser.add_argument("--out", default=str(PROJECT / "log" / "fusion_matrix.json"))
    parser.add_argument("--markdown", default=None, help="另存一份 Markdown 表格")
    parser.add_argument("--no-log", action="store_true", help="不追加实验表")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--initial-speed", type=float, default=None,
                        help="不传则按开头约 1 s 的像素位移判断：静止为 0，否则 1.0")
    parser.add_argument("--dump-dir", default=None, help="把每组估计轨迹写成 TUM")
    return parser.parse_args(argv)


def ensure_sequence(root: Path, seed: int) -> Path:
    """seed=0 用共用序列；其它种子缺了就按平台模型现生成。"""
    directory = Path(root) / f"loop_seed{seed}"
    if not (directory / "sequence.npz").exists():
        save_sequence(generate_sequence(seed=int(seed), noise=True), directory)
        print(f"已生成 {directory}")
    return directory


def _path_length(xy) -> float:
    points = np.asarray(xy, dtype=float)
    if points.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum())


def _position_errors(times, poses, gt_times, gt_poses) -> np.ndarray:
    times = np.asarray(times, dtype=float)
    poses = np.asarray(poses, dtype=float)
    gt_times = np.asarray(gt_times, dtype=float)
    gt_poses = np.asarray(gt_poses, dtype=float)
    truth = np.column_stack([
        np.interp(times, gt_times, gt_poses[:, 0]),
        np.interp(times, gt_times, gt_poses[:, 1]),
    ])
    return np.linalg.norm(truth - poses[:, :2], axis=1)


def evaluate_one(directory: Path, sensors, *, seed: int, name: str, max_frames=None,
                 initial_speed=None, dump_dir=None) -> dict:
    sequence = load_sequence(directory)
    associations = load_associations(directory)
    # 组合名用的是短别名，run_sequence 认的是平台传感器 id，这里统一过一遍 parse_sensors。
    platform_sensors = parse_sensors(",".join(sensors))
    speed = resolve_initial_speed(sequence, initial_speed)
    started = perf_counter()
    times, poses, ekf = run_sequence(sequence, associations, platform_sensors,
                                     initial_speed=speed, max_frames=max_frames)
    elapsed = perf_counter() - started
    times = np.asarray(times, dtype=float)
    poses = np.asarray(poses, dtype=float)
    ate, rpe, _ = evaluate_poses(times, poses, sequence.gt_times, sequence.gt_poses)
    errors = _position_errors(times, poses, sequence.gt_times, sequence.gt_poses)
    landmark_ids = [int(value) for value in sorted(ekf.initialized)]
    land = (map_rms(ekf, np.asarray(sequence.gt_map), landmark_ids) if landmark_ids
            else float("nan"))
    truth_path = _path_length(sequence.gt_poses)
    est_path = _path_length(poses)
    if dump_dir is not None:
        dump = Path(dump_dir)
        dump.mkdir(parents=True, exist_ok=True)
        write_tum(dump / f"{name}.tum", times, poses)
    return {
        "seed": int(seed), "name": name, "sensors": "+".join(sensors),
        "ate_m": float(ate), "rpe_m": float(rpe), "map_rms_m": float(land),
        "max_error_m": float(errors.max()) if errors.size else float("nan"),
        "path_m": float(est_path), "path_ratio": float(est_path / truth_path) if truth_path else float("nan"),
        "accepted": int(ekf.updates_accepted), "rejected": int(ekf.updates_rejected),
        "landmarks": int(len(landmark_ids)), "elapsed_s": float(elapsed),
        "initial_speed": float(speed),
    }


def margins(rows, seed: int) -> list[dict]:
    """同一基准下加一个传感器的 ATE 减少量。"""
    lookup = {row["name"]: row for row in rows if row["seed"] == seed}
    out = []
    for name, sensors in COMBINATIONS:
        for candidate in SENSOR_ORDER:
            if candidate in sensors:
                continue
            extended = canonical(sensors + (candidate,))
            if extended in lookup:
                out.append({"base": name, "added": candidate, "extended": extended,
                            "ate_base_m": lookup[name]["ate_m"],
                            "ate_extended_m": lookup[extended]["ate_m"],
                            "gain_m": lookup[name]["ate_m"] - lookup[extended]["ate_m"]})
    return out


def render(rows, seeds) -> str:
    lines = []
    extra = all("max_error_m" in row and "path_ratio" in row for row in rows)
    header = ("| 组合 | " + " | ".join(f"ATE seed{s} [m]" for s in seeds)
              + " | ATE 均值 [m] | RPE 均值 [m] | 地图 RMS [m] | 接受/拒绝 |")
    if extra:
        header += " 最大误差 [m] | 路程比 |"
    lines.append(header)
    lines.append("|" + "---|" * (len(seeds) + 5 + (2 if extra else 0)))
    for name, _ in COMBINATIONS:
        subset = [row for row in rows if row["name"] == name]
        if not subset:
            continue
        cells = [f"{row['ate_m']:.4f}" for row in sorted(subset, key=lambda r: r["seed"])]
        ate = float(np.mean([row["ate_m"] for row in subset]))
        rpe = float(np.mean([row["rpe_m"] for row in subset]))
        lands = [row["map_rms_m"] for row in subset if np.isfinite(row["map_rms_m"])]
        land = float(np.mean(lands)) if lands else float("nan")
        accepted = int(sum(row["accepted"] for row in subset))
        rejected = int(sum(row["rejected"] for row in subset))
        line = (f"| {name} | " + " | ".join(cells)
                + f" | {ate:.4f} | {rpe:.4f} | {land:.4f} | {accepted}/{rejected} |")
        if extra:
            max_error = float(np.mean([row["max_error_m"] for row in subset]))
            path_ratio = float(np.mean([row["path_ratio"] for row in subset]))
            line += f" {max_error:.4f} | {path_ratio:.3f} |"
        lines.append(line)
    return "\n".join(lines)


def render_margins(rows, seeds) -> str:
    combined = []
    for seed in seeds:
        combined.extend(margins(rows, seed))
    keys = []
    for item in combined:
        key = (item["base"], item["added"])
        if key not in keys:
            keys.append(key)
    lines = ["| 基准 | 加上 | ATE 减少量 [m]（正=有帮助） |", "|---|---|---|"]
    for base, added in keys:
        values = [item["gain_m"] for item in combined
                  if item["base"] == base and item["added"] == added]
        lines.append(f"| {base} | {added} | {float(np.mean(values)):+.4f} |")
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if args.data:
        # 指定序列时只有一个口径：把它的名字当标签，seed 只用于分组。
        directories = [(args.label, 0, Path(args.data))]
    else:
        directories = [("P1", seed, ensure_sequence(Path(args.root), seed)) for seed in seeds]
    rows = []
    for label, seed, directory in directories:
        for name, sensors in COMBINATIONS:
            row = evaluate_one(directory, sensors, seed=seed, name=name,
                               max_frames=args.max_frames, initial_speed=args.initial_speed,
                               dump_dir=args.dump_dir)
            rows.append(row)
            print(f"seed{seed} {name:24s} ATE {row['ate_m']:9.4f} m  RPE {row['rpe_m']:8.4f}  "
                  f"地图 {row['map_rms_m']:7.4f}  最大 {row['max_error_m']:7.4f}  "
                  f"路程 {row['path_ratio']:.3f}  接受 {row['accepted']:6d} / "
                  f"拒绝 {row['rejected']:5d}  初速 {row['initial_speed']:.2f}  "
                  f"{row['elapsed_s']:5.1f} s")
            if not args.no_log:
                append_experiment(args.csv, name=f"{label}-{name}-s{seed}", seed=seed,
                                  ate=row["ate_m"], rpe=row["rpe_m"], elapsed_s=row["elapsed_s"],
                                  map_error=row["map_rms_m"], dataset=directory.name,
                                  note=f"融合线边际增益矩阵; sensors={row['sensors']}; "
                                       f"路标 id 来自仿真真值; gate=25; "
                                       f"initial_speed={row['initial_speed']:g}")

    table = render(rows, seeds)
    print()
    print(table)
    print()
    print(render_margins(rows, seeds))

    payload = {"label": directories[0][0], "sequences": [item[2].name for item in directories],
               "seeds": seeds, "rows": rows,
               "margins": [item for seed in seeds for item in margins(rows, seed)]}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {args.out}")
    if args.markdown:
        text = table + "\n\n" + render_margins(rows, seeds) + "\n"
        Path(args.markdown).write_text(text, encoding="utf-8")
        print(f"写出 {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
