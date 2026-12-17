"""从相同观测和初值独立重建局部 BA，比较 B 默认解、加长迭代解与 SciPy 解。"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def body_xy(pose, point):
    dx, dy = (point - pose[:, :2]).T
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    return np.column_stack((c * dx + s * dy, c * dy - s * dx))


def build_residual(window, meta):
    # 独立读取标定和权重，用数值微分求解，不引用 B 的投影、残差或雅可比。
    camera = meta["camera"]
    focal = np.array([camera["fx"], camera["fy"]])
    center = np.array([camera["cx"], camera["cy"]])
    rot = np.array(camera["R_bc"])
    shift = np.array(camera["t_bc_m"])
    sigma = max(0.5, camera["sigma_px"])
    edges = np.array(window["between"])
    i, j = edges[:, :2].astype(int).T
    pixels = np.array(window["pixels"]).reshape(-1, 4)
    k, p = pixels[:, :2].astype(int).T
    cut = 3 * (window["n"] - 1)

    def residual(x):
        poses = np.vstack((window["anchor"], x[:cut].reshape(-1, 3)))
        points = x[cut:].reshape(-1, 2)
        offsets = body_xy(poses[i], poses[j, :2]) - edges[:, 2:4]
        yaw = wrap(poses[j, 2] - poses[i, 2] - edges[:, 4])
        motion = np.column_stack((offsets, yaw)) / [0.24, 0.065, 0.06]

        xy = body_xy(poses[k], points[p])
        xyz = np.column_stack((xy, np.full(len(k), meta["landmark_z_m"])))
        cam = (xyz - shift) @ rot
        if np.any(cam[:, 2] <= 1e-6):
            return np.full(motion.size + 2 * len(k), 1e10)
        predicted = center + focal * cam[:, :2] / cam[:, 2:]
        return np.concatenate((motion.ravel(), ((pixels[:, 2:] - predicted) / sigma).ravel()))

    return residual


def compare(window, meta):
    residual = build_residual(window, meta)
    result = least_squares(residual, window["initial"], method="lm", jac="2-point",
                           ftol=1e-11, xtol=1e-11, gtol=1e-11)
    if not result.success:
        raise RuntimeError(f"t={window['t']} SciPy 求解失败 {result.message}")
    row = dict(start_s=window["t"], poses=window["n"], pixels=len(window["pixels"]),
               b_iters=window["iterations"], b_converged=int(window["converged"]),
               chi2_initial=window["before"], chi2_scipy=2 * result.cost)
    cut = 3 * (window["n"] - 1)
    for state, cost, label in [("initial", "before", "initial"), ("solution", "after", "b"),
                               ("extended", "extended_cost", "b50")]:
        x = np.asarray(window[state])
        r = residual(x)
        np.testing.assert_allclose(r @ r, window[cost], rtol=1e-9, atol=1e-9)
        if state == "initial":
            continue
        delta = x - result.x
        poses = delta[:cut].reshape(-1, 3)
        points = delta[cut:].reshape(-1, 2)
        row[f"chi2_{label}"] = window[cost]
        row[f"{label}_max_xy_m"] = np.linalg.norm(poses[:, :2], axis=1).max()
        row[f"{label}_max_yaw_rad"] = np.abs(wrap(poses[:, 2])).max()
        row[f"{label}_max_point_m"] = np.linalg.norm(points, axis=1).max(initial=0)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-python", default=sys.executable, help="运行 B 线的 Python")
    args = parser.parse_args()
    raw = subprocess.check_output(
        [args.sensor_python, "-B", "-m", "track_vio.experiments.export_ba_windows"], cwd=ROOT,
    )
    windows = json.loads(raw)
    meta = json.loads((ROOT / "data/loop_seed0/meta.json").read_text(encoding="utf-8"))
    rows = [compare(w, meta) for w in windows]
    with (HERE / "results" / "ba_check.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"BA windows={len(rows)}  B converged={sum(r['b_converged'] for r in rows)}")
    for label in ("b", "b50"):
        for metric in ("max_xy_m", "max_yaw_rad", "max_point_m"):
            key = f"{label}_{metric}"
            print(f"{key}={max(r[key] for r in rows):.7g}")


if __name__ == "__main__":
    main()
