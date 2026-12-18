"""检查纯视觉复现、惯性传播前后关键帧一致性及全帧和帧间误差。"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import CACHE, PROJECT
from ..dense_vio import fixed_loop, prepare, solve
from .repeat_seeds import dataset
from ..tight_coupled import run_legacy_vio
from ..visual_imu_ba import replay
from slam_platform import evaluate, load_sequence, read_tum, write_tum, wrap_angle
from slam_platform.metrics import interpolate_poses
from track_visual.bundle_adjustment import correct_frames
from track_visual.run_slam import run_slam


def compare(times, poses, reference_times, reference):
    np.testing.assert_array_equal(times, reference_times)
    dxy = np.linalg.norm(poses[:, :2] - reference[:, :2], axis=1)
    dyaw = np.abs(wrap_angle(poses[:, 2] - reference[:, 2]))
    if not (dxy.max() <= 1e-9 and dyaw.max() <= 1e-9):
        raise ValueError(f"与 B 基线不一致，最大位置差 {dxy.max()} m，最大航向差 {dyaw.max()} rad")
    return dict(frames=len(times), max_xy_m=dxy.max(), max_yaw_rad=dyaw.max())


def relative_displacements(x):
    z = x[:, 0] + 1j * x[:, 1]
    return (z[10:] - z[:-10]) * np.exp(-1j*x[:-10, 2])


def validate(seed):
    with TemporaryDirectory(dir=CACHE) as tmp:
        work = Path(tmp)
        directory = dataset(seed, work)
        t = prepare(directory)
        seq = load_sequence(directory)
        off = solve(t, None, use_imu=False)
        checks = {}
        for name, poses in (("local", off.local), ("loop", off.poses)):
            ref = run_slam(directory, use_loop=name == "loop")
            diff = compare(off.times, poses, ref.times, ref.poses)
            checks.update({f"visual_{name}_{k}": v for k, v in diff.items()})
        if seed == 0:
            compare(off.times, off.poses, *read_tum(PROJECT / "track_visual" / "est.tum"))

        final = solve(t, seq)
        fixed, fixed_graph = fixed_loop(t, final.local)
        short = solve(t, seq, iterations=7, loop_mode='fixed')
        visual50, vr = replay(t.raw, t.indices, t.windows, iterations=50)
        baseline = correct_frames(t.raw, t.indices, final.local[t.indices])
        old = fixed_loop(t, baseline)[0]
        diff = compare(t.times[t.indices], fixed[t.indices], t.times[t.indices], old[t.indices])
        previous, _ = run_legacy_vio(directory)
        np.testing.assert_array_equal(previous.times, t.times)
        tracks = dict(ba_off=off.local, loop_off=off.poses, ba_on=final.local, loop_redetect=final.poses,
                      loop_on=fixed,
                      legacy=previous.poses, interpolated=old, ba_on7=short.local, loop_on7=short.poses,
                      ba_off50=visual50, loop_off50=fixed_loop(t, visual50)[0])
        counts = {key: sum(w.solve.converged for w in r.reports)
                  for key, r in [("off", off), ("on", final), ("on7", short)]}
        counts["off50"] = sum(w.converged for w in vr)
        counts["graph"] = int(final.graph_report.converged) if final.graph_report else ""
        check = dict(seed=seed, windows=len(t.windows), **counts, **diff,
                     fixed_edges=len(t.edges), redetected_edges=final.loop_count,
                     fixed_graph=int(fixed_graph.converged) if fixed_graph else "")
        np.testing.assert_allclose(np.diff(t.times), 0.1, atol=1e-9)
        truth = interpolate_poses(*read_tum(directory / "gt.tum"), t.times)
        key = np.zeros(len(t.times), bool)
        key[t.indices] = True
        pairs = key[:-10] & key[10:]
        rows = []
        for name, poses in tracks.items():
            path = work / f"{name}.tum"
            write_tum(path, t.times, poses)
            scores = evaluate(path, directory / "gt.tum")
            e2 = abs(relative_displacements(poses) - relative_displacements(truth))**2
            np.testing.assert_allclose(np.sqrt(e2.mean()), scores.rpe, atol=1e-10)
            rows.append(dict(seed=seed, name=name, ate=scores.ate, rpe=scores.rpe,
                             key_rpe=np.sqrt(e2[pairs].mean()), mid_rpe=np.sqrt(e2[~pairs].mean())))
        if seed == 0:
            np.savez_compressed(CACHE / "seed0.npz", times=t.times, **tracks)
        main = next(row for row in rows if row["name"] == "loop_redetect")
        print(f"seed={seed} ATE={main['ate']:.4f}, RPE={main['rpe']:.4f}", flush=True)
        return rows, {**check, **checks}


def additional_loops(seed):
    """在额外的噪声种子上只复核三种回环策略。"""
    with TemporaryDirectory(dir=CACHE) as tmp:
        work = Path(tmp)
        path = dataset(seed, work)
        data = prepare(path)
        final = solve(data, load_sequence(path))
        fixed, _ = fixed_loop(data, final.local)
        rows = []
        for name, poses, edges in [("ba_on", final.local, 0), ("loop_on", fixed, len(data.edges)),
                                   ("loop_redetect", final.poses, final.loop_count)]:
            output = work / f"{name}.tum"
            write_tum(output, data.times, poses)
            scores = evaluate(output, path / "gt.tum")
            rows.append(dict(seed=seed, name=name, edges=edges, ate=scores.ate, rpe=scores.rpe))
        return rows
