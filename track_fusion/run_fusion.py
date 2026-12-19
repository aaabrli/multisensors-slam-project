"""融合线单序列入口：可开关的传感器组合，统一用平台口径评分。

用法（仓库根目录）：

```text
py -3 -B -m track_fusion.run_fusion --sensors wheel,lidar
py -3 -B -m track_fusion.run_fusion --sensors imu,lidar,camera --name F-lvi
```

``--sensors`` 取值 ``wheel`` | ``imu`` | ``lidar`` | ``camera``，逗号分隔，至少要开一个；
至少要有一个运动源（``wheel`` 或 ``imu``），否则轨迹不会动。
路标取仿真事件带的真值 id，不做数据关联。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import append_experiment, evaluate, load_associations, load_sequence, write_tum  # noqa: E402
from slam_platform.conventions import wrap_angle  # noqa: E402
from slam_platform.sensors import backproject_pixel  # noqa: E402
from slam_platform.spec import CAMERA, LANDMARK_Z, WHEEL  # noqa: E402
from track_vio.dense_vio import estimate_initial_speed  # noqa: E402
from track_vio.event_buffer import ImuSample  # noqa: E402
from track_vio.preintegration import ImuNoise  # noqa: E402

from .ekf import FusionEkf  # noqa: E402

ALIASES = {"wheel": "wheel_odom", "imu": "imu", "lidar": "lidar_rb", "camera": "cam_px"}


def parse_sensors(text: str) -> tuple[str, ...]:
    names = [item.strip().lower() for item in text.split(",") if item.strip()]
    unknown = [name for name in names if name not in ALIASES]
    if unknown:
        raise ValueError(f"未知传感器 {unknown}，可选 {sorted(ALIASES)}")
    if not names:
        raise ValueError("至少要开一个传感器")
    if not ({"wheel", "imu"} & set(names)):
        raise ValueError("至少要有一个运动源（wheel 或 imu），否则轨迹不会动")
    return tuple(ALIASES[name] for name in names)


def _noise(seq):
    imu_meta = seq.meta["imu"]
    return ImuNoise(sigma_gyro=float(imu_meta["sigma_gyro"]),
                    sigma_accel=float(imu_meta["sigma_acc"]))


def _point_from_range_bearing(pose, measurement):
    distance, bearing = float(measurement[0]), float(measurement[1])
    angle = float(pose[2]) + bearing
    return np.array([float(pose[0]) + distance * np.cos(angle),
                     float(pose[1]) + distance * np.sin(angle)])


def resolve_initial_speed(seq, initial_speed=None) -> float:
    """显式初速优先；否则与 C 线同一规则，按开头约 1 s 的像素位移判断。"""
    if initial_speed is not None:
        return float(initial_speed)
    return float(estimate_initial_speed(seq))


def run_sequence(seq, associations, sensors, *, initial_speed=None, max_frames=None,
                 landmark_z=None, verbose=False):
    """按事件时间序跑一遍融合线，返回 (times, poses, ekf)。"""
    initial_speed = resolve_initial_speed(seq, initial_speed)
    events = list(seq.events)
    assoc = np.asarray(associations).reshape(-1)
    if assoc.size != len(events):
        raise ValueError("关联数组长度与事件数不一致")
    landmark_z = float(seq.meta.get("landmark_z_m", LANDMARK_Z) if landmark_z is None else landmark_z)
    camera = CAMERA
    landmark_ids = sorted({int(value) for value in assoc if int(value) >= 0})
    use_wheel = "wheel_odom" in sensors
    use_imu = "imu" in sensors
    use_lidar = "lidar_rb" in sensors
    use_camera = "cam_px" in sensors

    ekf = FusionEkf(seq.gt_poses[0], landmark_ids, landmark_z=landmark_z, camera=camera,
                    sigma_range=float(seq.meta["lidar"]["sigma_range_m"]),
                    sigma_bearing=float(seq.meta["lidar"]["sigma_bearing_rad"]),
                    sigma_pixel=float(seq.meta["camera"]["sigma_px"]),
                    sigma_wheel_trans=float(seq.meta["wheel"]["sigma_trans_m"]),
                    sigma_wheel_rot=float(seq.meta["wheel"]["sigma_rot_rad"]),
                    imu_noise=_noise(seq), initial_speed=initial_speed)
    frame_times = {float(event[0]) for event in events if event[1] == "cam_px"}
    wheel_dt = 1.0 / float(seq.meta["wheel"]["rate_hz"])
    times: list[float] = []
    poses: list[np.ndarray] = []
    imu_previous = float(seq.meta.get("t0", 0.0))
    wheel_previous = None
    i = 0
    n = len(events)
    while i < n:
        t = float(events[i][0])
        j = i
        while j < n and float(events[j][0]) == t:
            j += 1
        group = list(range(i, j))

        for k in group:  # 1) IMU 预测
            if events[k][1] != "imu" or not use_imu:
                continue
            sample = np.asarray(events[k][2], dtype=float)
            ekf.predict_inertial([ImuSample(t=t, gyro=sample[0:3], accel=sample[3:6])],
                                 start_time=imu_previous, end_time=t)
            imu_previous = t

        wheel = [k for k in group if events[k][1] == "wheel_odom"]  # 2) 轮速
        if wheel and use_wheel:
            reading = np.asarray(events[wheel[0]][2], dtype=float)
            dt = wheel_dt if wheel_previous is None else t - wheel_previous
            if use_imu:
                ekf.update_wheel_speed(float(reading[0]), dt)
            else:
                ekf.predict_wheel(float(reading[0]), float(reading[1]), dt)
            wheel_previous = t

        lidar = [k for k in group if events[k][1] == "lidar_rb"]  # 3) 激光
        if lidar and use_lidar:
            for k in lidar:
                landmark = int(assoc[k])
                if landmark < 0:
                    continue
                measurement = np.asarray(events[k][2], dtype=float)
                if landmark not in ekf.initialized:
                    ekf.initialize_landmark(landmark, _point_from_range_bearing(ekf.pose, measurement),
                                            sigma=0.5)
                else:
                    ekf.update_range_bearing(landmark, measurement[:2])

        cam = [k for k in group if events[k][1] == "cam_px"]  # 4) 相机
        if cam and use_camera:
            for k in cam:
                landmark = int(assoc[k])
                if landmark < 0:
                    continue
                measurement = np.asarray(events[k][2], dtype=float)
                if landmark not in ekf.initialized:
                    point = backproject_pixel(ekf.pose, float(measurement[0]), float(measurement[1]),
                                              landmark_z, camera)
                    if point is not None:
                        ekf.initialize_landmark(landmark, point, sigma=1.0)
                else:
                    ekf.update_pixel(landmark, measurement[:2])

        if t in frame_times:
            times.append(t)
            poses.append(ekf.pose)
            if max_frames is not None and len(times) >= int(max_frames):
                break
        i = j
        if verbose and len(times) % 200 == 0 and times:
            print(f"t={times[-1]:7.2f} s 帧 {len(times):5d} 路标 {len(ekf.initialized):2d}", flush=True)
    return np.asarray(times, dtype=float), np.asarray(poses, dtype=float), ekf


def map_rms(ekf, gt_map, landmark_ids) -> float:
    """估计路标与真值路标的 RMS（按真值 id 一一对应）。"""
    truth = np.asarray(gt_map, dtype=float)
    errors = [np.linalg.norm(ekf.landmark_xy(index) - truth[int(index)])
              for index in landmark_ids if int(index) < truth.shape[0]]
    if not errors:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(errors))))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="多传感器融合线")
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "loop_seed0")
    parser.add_argument("--sensors", default="wheel,lidar")
    parser.add_argument("--out", type=Path, default=PROJECT / "track_fusion" / "est_fusion.tum")
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=PROJECT / "log" / "experiments.csv")
    parser.add_argument("--name", default=None)
    parser.add_argument("--initial-speed", type=float, default=None,
                        help="不传则按开头约 1 s 的像素位移判断：静止为 0，否则 1.0")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    sensors = parse_sensors(args.sensors)
    started = perf_counter()
    seq = load_sequence(args.data)
    associations = load_associations(args.data)
    initial_speed = resolve_initial_speed(seq, args.initial_speed)
    times, poses, ekf = run_sequence(seq, associations, sensors, initial_speed=initial_speed,
                                     max_frames=args.max_frames, verbose=args.verbose)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_tum(args.out, times, poses)
    ate, rpe, _ = evaluate(args.out, Path(args.data) / "gt.tum")
    seed = int(seq.meta["seed"] if args.seed is None else args.seed)
    map_error = map_rms(ekf, seq.gt_map, sorted(ekf.initialized))
    elapsed = perf_counter() - started
    name = args.name or "fusion-" + "+".join(key for key, value in ALIASES.items() if value in sensors)
    summary = {
        "name": name, "sensors": list(sensors), "frames": int(times.size),
        "ate_m": float(ate), "rpe_m": float(rpe), "map_rms_m": map_error,
        "elapsed_s": float(elapsed), "initial_speed": float(initial_speed),
        "landmarks_initialized": len(ekf.initialized),
        "updates_accepted": int(ekf.updates_accepted), "updates_rejected": int(ekf.updates_rejected),
        "mean_landmark_sigma_m": float(np.mean([ekf.landmark_sigma_xy(index)
                                                 for index in ekf.initialized])) if ekf.initialized else 0.0,
        "out": str(args.out),
    }
    if not args.no_log:
        append_experiment(args.csv, name=name, seed=seed, ate=ate, rpe=rpe, elapsed_s=elapsed,
                          map_error=map_error, dataset=seq.meta.get("dataset", ""),
                          note=(f"融合线; sensors={'+'.join(key for key, value in ALIASES.items() if value in sensors)}"
                                f"; 运动源={'imu' if 'imu' in sensors else 'wheel'}"
                                f"; initial_speed={initial_speed:g}"
                                f"; 路标 id 来自仿真真值; gate=25"))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
