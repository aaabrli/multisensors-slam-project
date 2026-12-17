"""C 线主入口。默认使用视觉 BA、IMU 预积分、帧间传播和固定视觉回环。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import append_experiment, evaluate, load_sequence, wrap_angle, write_tum
from track_visual.bundle_adjustment import local_bundle_adjustment
from track_visual.lsq import SolveReport, least_squares
from track_visual.loop_closure import close_loops
from track_visual.planar_geometry import compose, relative
from track_visual.visual_odometry import run_odometry

from .event_buffer import ImuSample, extract_imu
from .preintegration import ImuNoise, PreintegratedImu, preintegrate
from .vio_factors import STATE_DIM, huber_block, imu_factor, sqrt_information, visual_factor

DEFAULT_ITERATIONS = 20


@dataclass(frozen=True, eq=False)
class WindowReport:
    begin: int
    end: int
    visual_factors: int
    landmarks: int
    solve: SolveReport


@dataclass(frozen=True, eq=False)
class TightVioResult:
    times: np.ndarray
    states: np.ndarray
    landmarks: dict[int, np.ndarray]
    reports: tuple[WindowReport, ...]
    bias_history: np.ndarray

    @property
    def poses(self) -> np.ndarray:
        return self.states[:, :3]


def _keyframe_indices(length: int, stride: int) -> np.ndarray:
    if length < 2 or stride < 1:
        raise ValueError("关键帧需要至少两个时刻，stride必须为正")
    return np.unique(np.r_[np.arange(0, length, stride), length - 1]).astype(np.intp)


def _initial_states(times: np.ndarray, poses: np.ndarray, initial_speed: float) -> np.ndarray:
    states = np.zeros((len(times), STATE_DIM), dtype=float)
    states[:, :3] = poses
    states[0, 3:5] = initial_speed * np.array(
        [np.cos(poses[0, 2]), np.sin(poses[0, 2])], dtype=float
    )
    for index in range(1, len(times)):
        dt = float(times[index] - times[index - 1])
        states[index, 3:5] = (poses[index, :2] - poses[index - 1, :2]) / dt
    if len(times) > 2:
        states[1:-1, 3:5] = 0.25 * states[:-2, 3:5] + 0.5 * states[1:-1, 3:5] + 0.25 * states[2:, 3:5]
    return states


def _imu_sample_windows(
    sequence,
    times,
    *,
    imu_stride=1,
    injected_gyro_bias=0.0,
    injected_accel_bias=(0.0, 0.0),
):
    if int(imu_stride) != imu_stride or imu_stride < 1:
        raise ValueError("imu_stride必须是正整数")
    injected_accel_bias = np.asarray(injected_accel_bias, dtype=float).reshape(-1)
    if injected_accel_bias.shape != (2,):
        raise ValueError("injected_accel_bias必须是二维向量")
    original = extract_imu(sequence.events)
    selected = original[int(imu_stride) - 1::int(imu_stride)]
    imu = [
        ImuSample(
            sample.t,
            sample.gyro + np.array([0.0, 0.0, injected_gyro_bias]),
            sample.accel + np.array([injected_accel_bias[0], injected_accel_bias[1], 0.0]),
        )
        for sample in selected
    ]
    windows: list[tuple[ImuSample, ...]] = []
    cursor = 0
    for left, right in zip(times[:-1], times[1:], strict=True):
        while cursor < len(imu) and imu[cursor].t <= left + 1e-9:
            cursor += 1
        begin = cursor
        while cursor < len(imu) and imu[cursor].t <= right + 1e-9:
            cursor += 1
        samples = tuple(imu[begin:cursor])
        if not samples or abs(samples[-1].t - right) > 1e-9:
            raise ValueError(f"IMU降采样后没有覆盖关键帧区间({left}, {right}]")
        windows.append(samples)
    return windows


def _preintegrate_windows(sequence, times, sample_windows, *, gyro_bias=0.0, accel_bias=(0.0, 0.0)):
    meta = sequence.meta["imu"]
    noise = ImuNoise(float(meta["sigma_gyro"]), float(meta["sigma_acc"]))
    measurements: list[PreintegratedImu] = []
    for left, right, samples in zip(times[:-1], times[1:], sample_windows, strict=True):
        measurements.append(
            preintegrate(
                samples,
                start_time=float(left),
                end_time=float(right),
                gyro_bias=gyro_bias,
                accel_bias=accel_bias,
                noise=noise,
            )
        )
    return measurements


def _observations_at_keyframes(tracks, times):
    time_to_index = {round(float(timestamp), 9): index for index, timestamp in enumerate(times)}
    result: dict[int, list[tuple[int, np.ndarray]]] = {}
    for track_id, observations in tracks.items():
        selected = []
        for observation in observations:
            keyframe = time_to_index.get(round(float(observation.timestamp), 9))
            if keyframe is not None:
                selected.append((keyframe, np.asarray(observation.pixel, dtype=float).copy()))
        if selected:
            result[int(track_id)] = selected
    return result


def _estimate_bias_from_visual(times, poses, sample_windows):
    """用纯视觉运动稳健初始化常值[陀螺z、加计x、加计y]零偏。"""
    times = np.asarray(times, dtype=float)
    poses = np.asarray(poses, dtype=float)
    velocity = np.gradient(poses[:, :2], times, axis=0)
    acceleration = np.gradient(velocity, times, axis=0)
    # 抑制视觉位置二阶差分的高频噪声；窗口约1.1秒（10 Hz主配置）。
    width = min(11, len(times) if len(times) % 2 else len(times) - 1)
    width = max(width, 1)
    kernel = np.ones(width, dtype=float) / width
    acceleration = np.column_stack(
        [np.convolve(acceleration[:, axis], kernel, mode="same") for axis in range(2)]
    )

    gyro_candidates = []
    accel_candidates = []
    for index, samples in enumerate(sample_windows, start=1):
        dt = float(times[index] - times[index - 1])
        mean_gyro = float(np.mean([sample.gyro[2] for sample in samples]))
        mean_accel = np.mean([sample.accel[:2] for sample in samples], axis=0)
        visual_rate = wrap_angle(float(poses[index, 2] - poses[index - 1, 2])) / dt
        gyro_candidates.append(mean_gyro - visual_rate)
        theta = float(poses[index, 2])
        c, s = np.cos(theta), np.sin(theta)
        world_accel = acceleration[index]
        body_accel = np.array(
            [c * world_accel[0] + s * world_accel[1],
             -s * world_accel[0] + c * world_accel[1]],
            dtype=float,
        )
        accel_candidates.append(mean_accel - body_accel)
    return np.array(
        [
            np.median(gyro_candidates),
            *np.median(np.asarray(accel_candidates), axis=0),
        ],
        dtype=float,
    )


def _initialize_point(camera, states, records):
    candidates = []
    for state_index, pixel in records:
        point = camera.backproject_plane(states[state_index, :3], pixel)
        if point is not None and np.all(np.isfinite(point)):
            candidates.append(point[:2])
    if not candidates:
        return None
    return np.median(np.asarray(candidates), axis=0)


def _select_visual(camera, states, track_records, point_estimates, visual_gate_px):
    """只依赖位姿和像素。配对实验中两次求解共用同一组路标初值与观测。"""
    selected_points: dict[int, np.ndarray] = {}
    selected_observations: list[tuple[int, int, np.ndarray]] = []
    for track_id, records in track_records.items():
        if len(records) < 2:
            continue
        point = point_estimates.get(track_id)
        if point is None:
            point = _initialize_point(camera, states, records)
        if point is None:
            continue
        accepted = []
        for state_index, pixel in records:
            try:
                residual, _, _ = visual_factor(camera, states[state_index], point, pixel)
            except ValueError:
                continue
            if np.linalg.norm(residual) <= visual_gate_px:
                accepted.append((state_index, pixel))
        if len(accepted) >= 2:
            selected_points[track_id] = np.asarray(point, dtype=float).copy()
            selected_observations.extend((state_index, track_id, pixel) for state_index, pixel in accepted)
    return selected_points, selected_observations


def _window_problem(
    camera,
    states,
    measurements,
    track_records,
    point_estimates,
    *,
    sample_windows=None,
    interval_times=None,
    imu_noise=None,
    bias_initial=(0.0, 0.0, 0.0),
    estimate_bias=False,
    bias_prior_sigma=(0.005, 0.03, 0.03),
    visual_gate_px: float,
    huber_px: float,
    iterations: int,
    pixel_loss=huber_block,
    selected_visual=None,
):
    n_states = len(states)
    # 消融时传入空的预积分列表。纯像素残差与速度无关，去掉对应的两列。
    free_dim = STATE_DIM if len(measurements) else 3
    state_variable_dim = (n_states - 1) * free_dim
    bias_variable_dim = 3 if estimate_bias else 0
    bias_initial = np.asarray(bias_initial, dtype=float).reshape(-1)
    bias_prior_sigma = np.asarray(bias_prior_sigma, dtype=float).reshape(-1)
    if bias_initial.shape != (3,) or bias_prior_sigma.shape != (3,) or np.any(bias_prior_sigma <= 0):
        raise ValueError("bias_initial与bias_prior_sigma必须是三个有效分量")
    if estimate_bias and (
        sample_windows is None or interval_times is None or imu_noise is None
    ):
        raise ValueError("估计零偏时必须提供原始IMU窗口、区间时间和噪声")
    bias_jacobians = None
    if estimate_bias:
        local_measurements = []
        bias_jacobians = []
        steps = np.array([1e-6, 1e-5, 1e-5])
        for index, samples in enumerate(sample_windows):
            left = float(interval_times[index])
            right = float(interval_times[index + 1])
            base = preintegrate(
                samples,
                start_time=left,
                end_time=right,
                gyro_bias=float(bias_initial[0]),
                accel_bias=bias_initial[1:3],
                noise=imu_noise,
            )
            derivative = np.empty((5, 3), dtype=float)
            for bias_index, step in enumerate(steps):
                plus = bias_initial.copy()
                minus = bias_initial.copy()
                plus[bias_index] += step
                minus[bias_index] -= step
                plus_measurement = preintegrate(
                    samples,
                    start_time=left,
                    end_time=right,
                    gyro_bias=float(plus[0]),
                    accel_bias=plus[1:3],
                    noise=imu_noise,
                )
                minus_measurement = preintegrate(
                    samples,
                    start_time=left,
                    end_time=right,
                    gyro_bias=float(minus[0]),
                    accel_bias=minus[1:3],
                    noise=imu_noise,
                )
                plus_delta = np.r_[
                    plus_measurement.delta_p,
                    plus_measurement.delta_v,
                    plus_measurement.delta_theta,
                ]
                minus_delta = np.r_[
                    minus_measurement.delta_p,
                    minus_measurement.delta_v,
                    minus_measurement.delta_theta,
                ]
                derivative[:, bias_index] = (plus_delta - minus_delta) / (2.0 * step)
            local_measurements.append(base)
            bias_jacobians.append(derivative)
        measurements = local_measurements
    imu_whiten = [sqrt_information(item.covariance[:5, :5], eigenvalue_floor=1e-10)
                  for item in measurements]
    pixel_whiten = np.eye(2) / max(float(camera.sigma_px), 0.5)

    if selected_visual is None:
        selected_visual = _select_visual(camera, states, track_records, point_estimates, visual_gate_px)
    selected_points, selected_observations = selected_visual

    point_ids = sorted(selected_points)
    point_columns = {
        track_id: state_variable_dim + bias_variable_dim + 2 * index
        for index, track_id in enumerate(point_ids)
    }
    initial = np.r_[
        states[1:, :free_dim].reshape(-1),
        bias_initial if estimate_bias else np.empty(0),
        *(selected_points[track_id] for track_id in point_ids),
    ]
    residual_rows = (
        5 * len(measurements)
        + (3 if estimate_bias else 0)
        + 2 * len(selected_observations)
    )

    def unpack(value):
        state_values = states.copy()
        state_values[1:, :free_dim] = value[:state_variable_dim].reshape(-1, free_dim)
        bias = (
            value[state_variable_dim:state_variable_dim + 3]
            if estimate_bias
            else bias_initial
        )
        points = {
            track_id: value[column:column + 2]
            for track_id, column in point_columns.items()
        }
        return state_values, bias, points

    def linearize(value):
        state_values, bias, points = unpack(value)
        residuals = np.empty(residual_rows, dtype=float)
        jacobian = np.zeros((residual_rows, len(value)), dtype=float)
        row = 0
        for index, (base_measurement, whiten) in enumerate(zip(measurements, imu_whiten, strict=True)):
            measurement = base_measurement
            if estimate_bias:
                corrected = np.r_[
                    base_measurement.delta_p,
                    base_measurement.delta_v,
                    base_measurement.delta_theta,
                ] + bias_jacobians[index] @ (bias - bias_initial)
                measurement = PreintegratedImu(
                    dt=base_measurement.dt,
                    delta_p=corrected[:2],
                    delta_v=corrected[2:4],
                    delta_theta=float(corrected[4]),
                    covariance=base_measurement.covariance,
                    n_samples=base_measurement.n_samples,
                )
            residual, jac_left, jac_right = imu_factor(
                state_values[index], state_values[index + 1], measurement
            )
            rows = slice(row, row + 5)
            residuals[rows] = whiten @ residual
            if index > 0:
                left_column = STATE_DIM * (index - 1)
                jacobian[rows, left_column:left_column + STATE_DIM] = whiten @ jac_left
            right_column = STATE_DIM * index
            jacobian[rows, right_column:right_column + STATE_DIM] = whiten @ jac_right
            if estimate_bias:
                jacobian[rows, state_variable_dim:state_variable_dim + 3] = (
                    -whiten @ bias_jacobians[index]
                )
            row += 5

        if estimate_bias:
            rows = slice(row, row + 3)
            residuals[rows] = (bias - bias_initial) / bias_prior_sigma
            jacobian[rows, state_variable_dim:state_variable_dim + 3] = np.diag(1.0 / bias_prior_sigma)
            row += 3

        for state_index, track_id, pixel in selected_observations:
            rows = slice(row, row + 2)
            try:
                residual, jac_state, jac_point = visual_factor(
                    camera, state_values[state_index], points[track_id], pixel
                )
            except ValueError:
                return np.full(residual_rows, np.inf), jacobian
            residuals[rows], derivative = pixel_loss(pixel_whiten @ residual, huber_px)
            transform = derivative @ pixel_whiten
            if state_index > 0:
                column = free_dim * (state_index - 1)
                jacobian[rows, column:column + free_dim] = transform @ jac_state[:, :free_dim]
            point_column = point_columns[track_id]
            jacobian[rows, point_column:point_column + 2] = transform @ jac_point
            row += 2
        return residuals, jacobian

    def retract(value, increment):
        candidate = value + increment
        for state_index in range(n_states - 1):
            angle_column = free_dim * state_index + 2
            candidate[angle_column] = wrap_angle(candidate[angle_column])
        return candidate

    optimized, report = least_squares(
        linearize,
        initial,
        method="lm",
        iters=iterations,
        split=state_variable_dim + bias_variable_dim if point_ids else None,
        tolerance=1e-6,
        retract=retract,
    )
    optimized_states, optimized_bias, optimized_points = unpack(optimized)
    return optimized_states, optimized_bias, optimized_points, len(selected_observations), report


def run_legacy_vio(
    directory,
    *,
    keyframe_stride: int = 1,
    window: int = 20,
    advance: int = 10,
    initial_speed: float = 1.0,
    gyro_bias: float = 0.0,
    accel_bias=(0.0, 0.0),
    injected_gyro_bias: float = 0.0,
    injected_accel_bias=(0.0, 0.0),
    estimate_bias: bool = False,
    refine_bias: bool = False,
    imu_stride: int = 1,
    visual_gate_px: float = 8.0,
    huber_px: float = 3.0,
    iterations: int = DEFAULT_ITERATIONS,
    reuse_landmarks: bool = False,
    pixel_loss=huber_block,
) -> tuple[TightVioResult, object]:
    """默认按当前窗的位姿和观测重建路标初值。保留跨窗初值选项供消融复核。"""
    if not (window >= 3 and 1 <= advance < window):
        raise ValueError("窗口至少3帧，且advance须位于[1, window)内")
    sequence = load_sequence(directory)
    camera, odometry = run_odometry(directory)
    key_indices = _keyframe_indices(len(odometry.times), keyframe_stride)
    times = odometry.times[key_indices]
    raw_poses = odometry.poses[key_indices]
    states = _initial_states(times, raw_poses, initial_speed)
    sample_windows = _imu_sample_windows(
        sequence,
        times,
        imu_stride=imu_stride,
        injected_gyro_bias=injected_gyro_bias,
        injected_accel_bias=injected_accel_bias,
    )
    bias_current = np.array([gyro_bias, *np.asarray(accel_bias, dtype=float)], dtype=float)
    if estimate_bias:
        bias_poses, _ = local_bundle_adjustment(camera, odometry)
        bias_poses = close_loops(camera, odometry, bias_poses)[0]
        bias_current = _estimate_bias_from_visual(times, bias_poses[key_indices], sample_windows)
    measurements = _preintegrate_windows(
        sequence,
        times,
        sample_windows,
        gyro_bias=float(bias_current[0]),
        accel_bias=bias_current[1:3],
    )
    imu_meta = sequence.meta["imu"]
    imu_noise = ImuNoise(float(imu_meta["sigma_gyro"]), float(imu_meta["sigma_acc"]))
    observations = _observations_at_keyframes(odometry.tracks, times)
    points = {}
    if reuse_landmarks:
        points = {int(k): np.asarray(p[:2], dtype=float).copy() for k, p in odometry.landmarks.items()}

    reports: list[WindowReport] = []
    bias_history = []
    optimized_through = 0
    for begin in range(0, len(times) - 1, advance):
        end = min(begin + window, len(times))
        if optimized_through >= begin:
            anchor = optimized_through
            for index in range(optimized_through + 1, end):
                states[index, :3] = compose(
                    states[anchor, :3],
                    relative(raw_poses[anchor], raw_poses[index]),
                )
        local_records = {
            track_id: [(index - begin, pixel) for index, pixel in records if begin <= index < end]
            for track_id, records in observations.items()
        }
        local_records = {track_id: records for track_id, records in local_records.items() if len(records) >= 2}
        # 默认只把历史路标用于结果输出。空初值表触发窗内反投影和中位数初始化。
        optimized_states, optimized_bias, optimized_points, factor_count, solve = _window_problem(
            camera,
            states[begin:end].copy(),
            measurements[begin:end - 1],
            local_records,
            points if reuse_landmarks else {},
            sample_windows=sample_windows[begin:end - 1],
            interval_times=times[begin:end],
            imu_noise=imu_noise,
            bias_initial=bias_current,
            estimate_bias=refine_bias,
            visual_gate_px=visual_gate_px,
            huber_px=huber_px,
            iterations=iterations,
            pixel_loss=pixel_loss,
        )
        states[begin:end] = optimized_states
        bias_current = optimized_bias.copy()
        bias_history.append(bias_current.copy())
        points.update(optimized_points)
        reports.append(WindowReport(begin, end, factor_count, len(optimized_points), solve))
        optimized_through = max(optimized_through, end - 1)
        if end == len(times):
            break

    return TightVioResult(times, states, points, tuple(reports), np.asarray(bias_history)), sequence


def run_tight_vio(directory, **options):
    """正式轨迹、E4 与 E5 共用的估计器。旧版仅用于方法对照。"""
    from .dense_vio import estimate
    return estimate(directory, **options)


def _save_plot(path: Path, result, sequence) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    ax.plot(sequence.gt_poses[:, 0], sequence.gt_poses[:, 1], color="#222222", lw=2, label="ground truth")
    ax.plot(result.poses[:, 0], result.poses[:, 1], color="#1b9e77", lw=1.6, label="tight VIO")
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "loop_seed0")
    parser.add_argument("--out", type=Path, default=here / "est.tum")
    parser.add_argument("--plot", type=Path, default=here / "figures" / "tight_vio_trajectory.png")
    parser.add_argument("--experiments", type=Path, default=here / "experiments.csv")
    from .dense_vio import ITERATIONS
    parser.add_argument("--no-imu", action="store_true", help="复现 B 的视觉基线")
    loops = parser.add_mutually_exclusive_group()
    loops.add_argument("--no-loop", action="store_const", dest="loop_mode", const="none",
                       help="只输出局部 BA 结果")
    loops.add_argument("--fixed-loop", action="store_const", dest="loop_mode", const="fixed",
                       help="复用纯视觉回环约束，默认在当前轨迹上重新检测")
    parser.set_defaults(loop_mode="redetect")
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--imu-stride", type=int, default=1, help="1/2/5对应100/50/20 Hz")
    parser.add_argument("--bias-mode", choices=("known", "estimate", "zero"), default="known")
    parser.add_argument("--inject-gyro-bias", type=float, default=0.0)
    parser.add_argument("--inject-accel-bias-x", type=float, default=0.0)
    parser.add_argument("--inject-accel-bias-y", type=float, default=0.0)
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    started = perf_counter()
    injected_accel = (args.inject_accel_bias_x, args.inject_accel_bias_y)
    if args.bias_mode == "known":
        assumed_gyro = args.inject_gyro_bias
        assumed_accel = injected_accel
    else:
        assumed_gyro = 0.0
        assumed_accel = (0.0, 0.0)
    result, sequence = run_tight_vio(
        args.data,
        use_imu=not args.no_imu,
        loop_mode=args.loop_mode,
        iterations=args.iterations,
        imu_stride=args.imu_stride,
        gyro_bias=assumed_gyro,
        accel_bias=assumed_accel,
        injected_gyro_bias=args.inject_gyro_bias,
        injected_accel_bias=injected_accel,
        estimate_bias=args.bias_mode == "estimate",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_tum(args.out, result.times, result.poses)
    ate, rpe, map_error = evaluate(args.out, Path(args.data) / "gt.tum")
    elapsed = perf_counter() - started
    _save_plot(args.plot, result, sequence)
    if not args.no_log:
        append_experiment(
            args.experiments,
            name="visual-ba" if args.no_imu else f"dense-vio-{args.bias_mode}-bias",
            seed=int(sequence.meta["seed"]),
            ate=ate,
            rpe=rpe,
            map_error=map_error,
            elapsed_s=elapsed,
            dataset=args.data.name,
            note=(f"python -B -m track_vio.tight_coupled; python={sys.version.split()[0]}; "
                  f"step_s=0.5; window=15; advance=6; imu={not args.no_imu}; loop_mode={result.loop_mode}; "
                  f"iterations={result.iterations}; imu_stride={args.imu_stride}; "
                  f"bias_mode={args.bias_mode}; injected_bias="
                  f"({args.inject_gyro_bias:g},{args.inject_accel_bias_x:g},"
                  f"{args.inject_accel_bias_y:g}); loop_edges={result.loop_count}; "
                  f"initial_speed=1; visual={sum(w.visual_factors > 0 for w in result.reports)}; "
                  f"converged={sum(w.solve.converged for w in result.reports)}/{len(result.reports)}"),
        )
    visual_factors = sum(report.visual_factors for report in result.reports)
    converged = sum(report.solve.converged for report in result.reports)
    print(
        f"frames={len(result.times)} keyframes={len(result.indices)} windows={len(result.reports)} "
        f"converged={converged} visual_factors={visual_factors} "
        f"loop_mode={result.loop_mode} edges={result.loop_count}"
    )
    print(f"ATE={ate:.3f} m  RPE={rpe:.3f} m  elapsed={elapsed:.3f} s")
    if len(result.bias_history):
        print(f"final_bias=[bg,bax,bay]={result.bias_history[-1]}")
    print(f"trajectory={args.out}")


if __name__ == "__main__":
    main()
