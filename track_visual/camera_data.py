"""从共享事件流构造相机帧，保留像素与原始事件的对应关系。"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from .camera_model import CameraModel

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "platform"))
from slam_platform import load_sequence, wrap_angle


@dataclass(frozen=True, eq=False)
class CameraFrame:
    timestamp: float
    pixels: np.ndarray  # (N, 2)，空帧为 (0, 2)
    event_indices: np.ndarray  # (N,)，索引指向完整事件流


def group_camera_frames(events, *, t0, rate_hz, end_time, time_tol=1e-9):
    """从 t0 后第一个采样周期开始组帧，按采样时钟补齐无观测帧。"""
    if not np.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("相机频率必须为有限正数")
    frame_count = max(0, int(np.floor((end_time - t0 + time_tol) * rate_hz)))
    groups = [[] for _ in range(frame_count)]
    for index, (timestamp, sensor_id, pixel) in enumerate(events):
        if sensor_id != "cam_px":
            continue
        tick = round((timestamp - t0) * rate_hz)
        if not (1 <= tick <= frame_count) or abs(timestamp - (t0 + tick / rate_hz)) > time_tol:
            raise ValueError(f"相机时间戳 {timestamp} 不在采样网格内")
        pixel = np.asarray(pixel, dtype=float)
        if pixel.shape != (2,) or not np.all(np.isfinite(pixel)):
            raise ValueError(f"事件 {index} 的像素必须为两个有限数")
        groups[tick - 1].append((index, pixel))

    frames = []
    for tick, observations in enumerate(groups, start=1):
        frames.append(CameraFrame(
            timestamp=t0 + tick / rate_hz,
            pixels=np.array([uv for _, uv in observations], dtype=float).reshape(-1, 2),
            event_indices=np.array([index for index, _ in observations], dtype=np.intp),
        ))
    return frames


def load_camera_frames(directory):
    """返回相机标定与帧列表。用事件流终点恢复空帧。"""
    return camera_frames_from_sequence(load_sequence(directory))


def camera_frames_from_sequence(sequence):
    """复用调用者已读取的序列，仅取事件流与标定。"""
    meta = sequence.meta
    camera = CameraModel.from_meta(meta)
    if "cam_px" not in meta["sensors"]:
        return camera, []
    t0 = float(meta["t0"])
    end_time = sequence.events[-1][0] if sequence.events else t0
    frames = group_camera_frames(sequence.events, t0=t0, rate_hz=camera.rate_hz, end_time=end_time)
    return camera, frames
