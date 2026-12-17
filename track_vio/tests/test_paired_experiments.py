"""配对实验的控制变量、时钟及统计口径。"""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from track_vio.experiments.repeat_seeds import PROJECT, summarize
from track_vio.tight_coupled import (
    DEFAULT_ITERATIONS, _imu_sample_windows, _initial_states, _observations_at_keyframes,
    _preintegrate_windows, _select_visual, _window_problem,
)
from slam_platform import load_sequence
from track_visual.visual_odometry import run_odometry
from track_visual.planar_geometry import compose, relative, rotation
from track_visual.lsq import least_squares


ARMS = ("imu_off", "imu_on")


def solve_pair(camera, odometry, measurements, *, window=20, advance=10):
    times = odometry.times
    vo = odometry.poses
    tracks = _observations_at_keyframes(odometry.tracks, times)
    poses = {name: vo.copy() for name in ARMS}
    velocity = np.array([1., 0.])  # 开启 IMU 时，首帧机体系的给定速度
    diagnostics = []
    for begin in range(0, len(times) - 1, advance):
        end = min(begin + window, len(times))
        # 以本窗首帧为原点，避免任一组的历史漂移影响另一组的像素筛选。
        local_vo = np.array([relative(vo[begin], pose) for pose in vo[begin:end]])
        initial = _initial_states(times[begin:end], local_vo, 1.)
        records = {k: [(i - begin, uv) for i, uv in obs if begin <= i < end]
                   for k, obs in tracks.items()}
        points, pixels = _select_visual(camera, initial, records, {}, 8.)
        counts = np.bincount([i for i, _, _ in pixels], minlength=len(initial))
        row = dict(start_s=times[begin], end_s=times[end - 1], landmarks=len(points),
                   pixels=len(pixels), empty_frames=int((counts == 0).sum()),
                   one_point_frames=int((counts == 1).sum()))
        for name in ARMS:
            states = initial.copy()
            imu = []
            if name == "imu_on":
                states[0, 3:] = velocity
                imu = measurements[begin:end - 1]
            fitted, _, _, _, report = _window_problem(
                camera, states, imu, records, {}, selected_visual=(points, pixels),
                visual_gate_px=8., huber_px=3., iterations=DEFAULT_ITERATIONS,
            )
            # 各自拼接窗口。最后一窗保留至序列末尾，其余只提交前 advance 帧。
            anchor = poses[name][begin].copy()
            stop = end if end == len(times) else begin + advance + 1
            poses[name][begin:stop] = [compose(anchor, p[:3]) for p in fitted[:stop - begin]]
            if name == "imu_on" and end < len(times):
                nxt = fitted[advance]
                velocity = rotation(nxt[2]).T @ nxt[3:]
            row[name + "_converged"] = int(report.converged)
        diagnostics.append(row)
        if end == len(times):
            break
    return poses, diagnostics


class PairedExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = PROJECT / "data" / "loop_seed0"
        seq = load_sequence(path)
        cls.camera, vo = run_odometry(path)
        # 32 帧包含两个完整窗口和一个尾窗。
        cls.vo = SimpleNamespace(times=vo.times[:32], poses=vo.poses[:32], tracks=vo.tracks)
        samples = _imu_sample_windows(seq, cls.vo.times)
        cls.imu = _preintegrate_windows(seq, cls.vo.times, samples)
        cls.shifted = _preintegrate_windows(seq, cls.vo.times, samples, gyro_bias=0.1)

    def test_paired_visual_inputs_and_no_inertial_leakage(self):
        with patch(__name__ + "._window_problem", wraps=_window_problem) as solve:
            pair, diagnostics = solve_pair(self.camera, self.vo, self.imu)
        self.assertEqual(len(diagnostics), 3)
        self.assertEqual(diagnostics[-1]["end_s"], self.vo.times[-1])
        self.assertEqual(solve.call_count, 6)
        for off, on in zip(solve.call_args_list[::2], solve.call_args_list[1::2]):
            off_points, off_pixels = off.kwargs["selected_visual"]
            on_points, on_pixels = on.kwargs["selected_visual"]
            self.assertIs(off_points, on_points)
            self.assertIs(off_pixels, on_pixels)
            np.testing.assert_array_equal(off.args[1][:, :3], on.args[1][:, :3])
            self.assertEqual(len(off.args[2]), 0)
            self.assertEqual(len(on.args[2]), len(on.args[1]) - 1)
        changed, _ = solve_pair(self.camera, self.vo, self.shifted)
        np.testing.assert_array_equal(pair["imu_off"], changed["imu_off"])
        self.assertGreater(np.max(np.abs(pair["imu_on"] - changed["imu_on"])), 1e-4)
        for poses in pair.values():
            self.assertEqual(poses.shape, self.vo.poses.shape)
            np.testing.assert_allclose(poses[0], self.vo.poses[0], atol=1e-12)

    def test_unobserved_pose_keeps_visual_initialization(self):
        states = np.array([[0., 0., 0., 1., 0.], [0.1, 0., 0., 1., 0.]])
        with patch("track_vio.tight_coupled.least_squares", wraps=least_squares) as solve:
            fitted, _, _, n, _ = _window_problem(
                self.camera, states, [], {}, {}, visual_gate_px=8., huber_px=3., iterations=20)
        self.assertEqual(len(solve.call_args.args[1]), 3)
        self.assertEqual(n, 0)
        np.testing.assert_array_equal(fitted, states)

    def test_sample_standard_deviation(self):
        rows = [dict(name="off", ate=1., rpe=0.2), dict(name="off", ate=3., rpe=0.4)]
        group, = summarize(rows)
        self.assertEqual(group["n"], 2)
        self.assertEqual(group["ate_mean"], 2.)
        self.assertAlmostEqual(group["rpe_sd"], np.sqrt(0.02))
