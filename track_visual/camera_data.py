"""从共享事件流构造相机帧，保留像素与原始事件的对应关系。"""

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

from .camera_model import CameraModel

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "platform"))
from slam_platform import load_sequence, wrap_angle


# 相机事件的两套坐标：二维像素（cam_px）与四维 [u, v, 相机系深度, 深度标准差]（cam_depth）。
PIXEL_SENSOR = "cam_px"
DEPTH_SENSOR = "cam_depth"
CAMERA_SENSORS = (PIXEL_SENSOR, DEPTH_SENSOR)


@dataclass(frozen=True, eq=False)
class CameraFrame:
    timestamp: float
    pixels: np.ndarray  # (N, 2)，空帧为 (0, 2)
    event_indices: np.ndarray  # (N,)，索引指向完整事件流
    depths: np.ndarray | None = None  # (N,) 相机系深度；无测深事件时为 None，缺失为 NaN


def group_camera_frames(events, *, t0, rate_hz, end_time, time_tol=1e-9):
    """从 t0 后第一个采样周期开始组帧，按采样时钟补齐无观测帧。"""
    if not np.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("相机频率必须为有限正数")
    frame_count = max(0, int(np.floor((end_time - t0 + time_tol) * rate_hz)))
    groups = [[] for _ in range(frame_count)]
    has_depth = False
    for index, (timestamp, sensor_id, observation) in enumerate(events):
        if sensor_id not in CAMERA_SENSORS:
            continue
        tick = round((timestamp - t0) * rate_hz)
        if not (1 <= tick <= frame_count) or abs(timestamp - (t0 + tick / rate_hz)) > time_tol:
            raise ValueError(f"相机时间戳 {timestamp} 不在采样网格内")
        observation = np.asarray(observation, dtype=float)
        if sensor_id == DEPTH_SENSOR:
            if observation.shape != (4,) or not np.all(np.isfinite(observation)):
                raise ValueError(f"事件 {index} 的测深必须为四个有限数")
            pixel = observation[:2]
            depth = float(observation[2])
            has_depth = True
        else:
            if observation.shape != (2,) or not np.all(np.isfinite(observation)):
                raise ValueError(f"事件 {index} 的像素必须为两个有限数")
            pixel = observation
            depth = float("nan")
        groups[tick - 1].append((index, pixel, depth))

    frames = []
    for tick, observations in enumerate(groups, start=1):
        frames.append(CameraFrame(
            timestamp=t0 + tick / rate_hz,
            pixels=np.array([uv for _, uv, _ in observations], dtype=float).reshape(-1, 2),
            event_indices=np.array([index for index, _, _ in observations], dtype=np.intp),
            depths=(np.array([d for _, _, d in observations], dtype=float)
                    if has_depth else None),
        ))
    return frames


def load_camera_frames(directory):
    """返回相机标定与帧列表。用事件流终点恢复空帧。"""
    return camera_frames_from_sequence(load_sequence(directory))


def camera_frames_from_sequence(sequence):
    """复用调用者已读取的序列，仅取事件流与标定。"""
    meta = sequence.meta
    camera = CameraModel.from_meta(meta)
    if not set(CAMERA_SENSORS) & set(meta["sensors"]):
        return camera, []
    t0 = float(meta["t0"])
    end_time = sequence.events[-1][0] if sequence.events else t0
    frames = group_camera_frames(sequence.events, t0=t0, rate_hz=camera.rate_hz, end_time=end_time)
    return camera, frames
