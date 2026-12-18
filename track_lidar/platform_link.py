"""把共享平台挂到 sys.path 上，并转发 A 线常用的平台函数。

单一真相源：坐标、角度 wrap、评估口径一律用 platform/slam_platform，
估计器不另写一套（docs/02 §0）。
"""
from __future__ import annotations

import sys
from pathlib import Path

_PLATFORM_DIR = Path(__file__).resolve().parents[1] / "platform"
if str(_PLATFORM_DIR) not in sys.path:
    sys.path.insert(0, str(_PLATFORM_DIR))

from slam_platform import (  # noqa: E402
    append_experiment,
    backproject_pixel,
    evaluate,
    evaluate_poses,
    generate_sequence,
    load_associations,
    load_sequence,
    nees,
    project_pixel,
    propagate_unicycle,
    range_bearing,
    read_tum,
    save_sequence,
    score_associations,
    wrap_angle,
    write_tum,
)
from slam_platform.spec import CAMERA, R_BC  # noqa: E402 相机参数对象（backproject_pixel 要它）

__all__ = [
    "CAMERA",
    "R_BC",
    "append_experiment",
    "backproject_pixel",
    "evaluate",
    "evaluate_poses",
    "generate_sequence",
    "load_associations",
    "load_sequence",
    "nees",
    "project_pixel",
    "propagate_unicycle",
    "range_bearing",
    "read_tum",
    "save_sequence",
    "score_associations",
    "wrap_angle",
    "write_tum",
]
