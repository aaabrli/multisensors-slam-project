"""Print the NEES table for every A dump (run from the repository root)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "platform"))

import numpy as np

from track_lidar import audit

NAMES = [
    "E1-ekf-nn",
    "E2-ekf-jcbb",
    "E1-graph-ekf",
    "E1-graph-odom",
    "E6-ekf-cam",
    "E1-ekf-ideal",
]


def main() -> int:
    print("name                 n     mean        median      in95     in99")
    for name in NAMES:
        path = ROOT / f"track_lidar/dump_{name}.npz"
        if not path.exists():
            print(f"{name:20s} (no dump)")
            continue
        d = np.load(path, allow_pickle=False)
        times, vals = audit.nees_series(
            d["times"], d["poses"], d["covs"], d["gt_times"], d["gt_poses"]
        )
        lo95, hi95 = audit.coverage_interval(3, 0.95)
        lo99, hi99 = audit.coverage_interval(3, 0.99)
        inside95 = float(np.mean((vals >= lo95) & (vals <= hi95)))
        inside99 = float(np.mean((vals >= lo99) & (vals <= hi99)))
        print(
            f"{name:20s} {len(vals):5d} {np.mean(vals):11.4f} {np.median(vals):11.4f} "
            f"{inside95:8.4f} {inside99:8.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
