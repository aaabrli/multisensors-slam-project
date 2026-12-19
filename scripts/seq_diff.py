"""核对两个序列目录的差别：默认逐传感器比数据，带第三个参数时再核对补上的纵向比力。

用法：
    py -3 -B scripts/seq_diff.py data/semi_viral_eee03 data/semi_viral_eee03_imuax a_x
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def table(path):
    with np.load(Path(path) / "sequence.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def col_diff(da, db, label):
    d = np.abs(np.asarray(da, dtype=float) - np.asarray(db, dtype=float))
    if d.ndim == 1:
        print(f"     {label}: max={np.max(d):.6g} n={int(np.count_nonzero(d))}")
        return
    parts = [f"c{c} max={np.max(d[:, c]):.6g} n={int(np.count_nonzero(d[:, c]))}" for c in range(d.shape[1])]
    print(f"     {label}: " + "; ".join(parts))


def main(argv):
    first, second = Path(argv[1]), Path(argv[2])
    print(f"A={first}\nB={second}")
    print("gt.tum 逐位一致:", md5(first / "gt.tum") == md5(second / "gt.tum"))
    a, b = table(first), table(second)
    assert sorted(a) == sorted(b), "传感器集合不同"
    for key in ("gt_map", "gt_pose", "gt_t"):
        col_diff(a[key], b[key], key)
    print("事件数:", a["t"].shape, b["t"].shape, "| 时间戳一致:", np.array_equal(a["t"], b["t"]))
    print("传感器名一致:", np.array_equal(np.asarray(a["sensor"]), np.asarray(b["sensor"])))
    za, zb = np.asarray(a["z"], dtype=float), np.asarray(b["z"], dtype=float)
    sensors = [str(s) for s in a["sensor"]]
    dims = np.asarray(a["z_dim"], dtype=int)
    for name in sorted(set(sensors)):
        idx = np.array([i for i, s in enumerate(sensors) if s == name])
        dim = int(dims[idx].max())
        col_diff(za[idx][:, :dim], zb[idx][:, :dim], f"{name} ({len(idx)} 条，dim={dim})")

    if len(argv) > 3:
        spec = importlib.util.spec_from_file_location(
            "gen", ROOT / "scripts" / "make_semi_sim_sequence.py")
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        args = gen.parse_args([])
        stamps, raw_xy = gen.load_ground_truth(gen.DEFAULT_GT)
        times, xy = gen.resample_path(stamps, raw_xy, duration=args.duration)
        xy = gen.gaussian_smooth(xy, args.smooth_sigma)
        theta_raw, _ = gen.path_heading(xy, window=args.heading_window,
                                        smooth_sigma=args.heading_sigma,
                                        min_coverage=args.heading_coverage)
        truth = gen.build_ground_truth(times, xy, theta_raw)
        v = np.asarray(truth.v_step)
        idx = np.array([i for i, s in enumerate(sensors) if s == "imu"])
        recorded = zb[idx][:, 3] - za[idx][:, 3]
        expected = np.zeros_like(recorded)
        for i in range(len(recorded)):
            k = i + 1
            if 1 <= k < len(v):
                expected[i] = (v[k] - v[k - 1]) / gen.DT
        print("补上的 a_x 与 (v[k]-v[k-1])/DT 最大差:",
              float(np.max(np.abs(recorded - expected))) if len(recorded) else "nan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
