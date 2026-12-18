"""固定场景，配对复跑 B 的视觉基线和 E5 的六种 IMU 条件。"""
from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from . import PROJECT, CACHE
from ..dense_vio import prepare
from .e5_sensitivity import INJECTED_BIAS, _case
from .experiment_output import score_run
from slam_platform import generate_sequence, load_sequence, read_tum, save_sequence, wrap_angle
from track_visual.run_slam import run_slam

SEEDS = range(10)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def dataset(seed, work):
    if seed == 0:
        return PROJECT / "data" / "loop_seed0"
    path = work / f"loop_seed{seed}"
    save_sequence(generate_sequence(seed=seed, noise=True), path)
    return path


def repeat_one(seed):
    with TemporaryDirectory(dir=CACHE) as tmp:
        work = Path(tmp)
        data = dataset(seed, work)
        start = perf_counter()
        visual = run_slam(data)
        metrics, _ = score_run(data, work, "visual_ba_loop", visual,
                               perf_counter() - start, seed, "visual_ba_loop")
        prepared = (prepare(data), load_sequence(data))
        rows = [dict(seed=seed, name="visual_ba_loop", ate=metrics.ate, rpe=metrics.rpe,
                     estimated_bg="", estimated_bax="", estimated_bay="", windows="",
                     converged="", visual_windows="", loop_mode="visual",
                     loop_edges=len(prepared[0].edges), graph_converged="", local_ate="", local_rpe="")]
        np.testing.assert_allclose(prepared[0].loop, visual.poses, atol=1e-9, rtol=0)
        cases = [(f"frequency_{100 // s}hz", s, np.zeros(3), "known") for s in (1, 2, 5)]
        cases += [(f"bias_{mode}", 1, INJECTED_BIAS, mode) for mode in ("zero", "known", "estimate")]
        for name, stride, bias, mode in cases:
            row, _ = _case(data, work, name=name, imu_stride=stride,
                           injected_bias=bias, mode=mode, log=None, prepared=prepared)
            windows = np.genfromtxt(work / f"{name}_windows.csv", delimiter=",", names=True)
            rows.append(dict(seed=seed, name=name, ate=row["ate"], rpe=row["rpe"],
                             estimated_bg=row["estimated_bg"], estimated_bax=row["estimated_bax"],
                             estimated_bay=row["estimated_bay"], windows=len(windows),
                             converged=int(windows["converged"].sum()),
                             visual_windows=int((windows["visual_factors"] > 0).sum()),
                             local_ate=row["local_ate"], local_rpe=row["local_rpe"],
                             loop_mode=row["loop_mode"], loop_edges=row["loop_edges"],
                             graph_converged=row["graph_converged"]))
            print(f"seed={seed} {name} ATE={row['ate']:.4f}", flush=True)

        poses = {}
        for row in rows:
            name = row["name"]
            times, poses[name] = read_tum(work / f"{name}.tum")
            np.testing.assert_array_equal(times, visual.times)
            if row["loop_mode"] == "redetect":
                _, poses[name + "_local"] = read_tum(work / f"{name}_local.tum")
        check = bias_check(seed, poses)
        return rows, check


def bias_check(seed, poses):
    """已知零偏补偿应恢复局部轨迹，再单独量化回环重选引起的差异。"""
    check = dict(seed=seed)
    for stage, suffix in (("local", "_local"), ("final", "")):
        diff = poses["frequency_100hz" + suffix] - poses["bias_known" + suffix]
        diff[:, 2] = wrap_angle(diff[:, 2])
        if stage == "local":
            np.testing.assert_allclose(diff, 0., atol=1e-8, rtol=0)
        check[stage + "_max_xy_m"] = np.linalg.norm(diff[:, :2], axis=1).max()
        check[stage + "_max_yaw_rad"] = abs(diff[:, 2]).max()
    return check


def summarize(rows):
    summary = []
    for name in dict.fromkeys(row["name"] for row in rows):
        group = [r for r in rows if r["name"] == name]
        entry = dict(name=name, n=len(group))
        for key in ("ate", "rpe"):
            values = np.array([float(r[key]) for r in group])
            entry[key + "_mean"] = values.mean()
            entry[key + "_sd"] = values.std(ddof=1)
        summary.append(entry)
    return summary
