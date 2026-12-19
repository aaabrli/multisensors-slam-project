"""多传感器融合线：把里程计、激光、相机、IMU 放进同一组状态的 EKF-SLAM。

与 A/B/C 三条线的分工：A 做轮速 + 激光、B 做单目、C 做相机 + IMU，各自只开一部分传感器；
本线把四种传感器做成可开关的预测与更新，用来回答「同一份数据上各自的边际增益」。
路标用仿真事件带真值 id，不做数据关联；关联难点由 A 线的 E2 单独考察。
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parents[1]
for _path in (str(_PROJECT), str(_PROJECT / "platform")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from .ekf import FusionEkf  # noqa: E402
from .models import (  # noqa: E402
    body_velocity,
    pixel_model,
    pose_from_state,
    propagate_arc,
    range_bearing_model,
    wheel_longitudinal_model,
    world_velocity,
)

__all__ = [
    "FusionEkf",
    "body_velocity",
    "pixel_model",
    "pose_from_state",
    "propagate_arc",
    "range_bearing_model",
    "wheel_longitudinal_model",
    "world_velocity",
]
