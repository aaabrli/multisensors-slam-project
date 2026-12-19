"""把 B 线的相机帧与特征跟踪结果转换为 C 线的稳定输入。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "platform"))

from slam_platform import load_sequence
from track_visual.camera_data import camera_frames_from_sequence
from track_visual.feature_tracker import FeatureTracker, TrackObservation
from track_visual.image_frontend import ImageFeatureTracker, load_image_frames


@dataclass(frozen=True, eq=False)
class TrackedCameraFrame:
    """一帧像素及其跨帧轨迹编号；空帧的三个数组长度均为零。"""

    timestamp: float
    pixels: np.ndarray
    track_ids: np.ndarray
    event_indices: np.ndarray

    def __post_init__(self) -> None:
        pixels = np.asarray(self.pixels, dtype=float).reshape(-1, 2).copy()
        track_ids = np.asarray(self.track_ids, dtype=np.intp).reshape(-1).copy()
        event_indices = np.asarray(self.event_indices, dtype=np.intp).reshape(-1).copy()
        if not (len(pixels) == len(track_ids) == len(event_indices)):
            raise ValueError("pixels、track_ids 与 event_indices 长度必须相同")
        if len(np.unique(track_ids)) != len(track_ids):
            raise ValueError("同一相机帧内的 track_id 必须一对一")
        if not np.isfinite(self.timestamp) or not np.all(np.isfinite(pixels)):
            raise ValueError("时间戳与像素必须是有限数")
        object.__setattr__(self, "pixels", pixels)
        object.__setattr__(self, "track_ids", track_ids)
        object.__setattr__(self, "event_indices", event_indices)


@dataclass(frozen=True, eq=False)
class VisualTrackData:
    """C 线构造视觉因子所需的数据，不包含B估计的视觉位姿。"""

    camera: Any
    frames: tuple[TrackedCameraFrame, ...]
    tracks: dict[int, tuple[TrackObservation, ...]]

    @property
    def observation_count(self) -> int:
        return int(sum(len(frame.pixels) for frame in self.frames))

    @property
    def empty_frame_count(self) -> int:
        return int(sum(len(frame.pixels) == 0 for frame in self.frames))


def visual_tracks_from_sequence(sequence, *, max_distance_px: float = 45.0) -> VisualTrackData:
    """运行B的像素前端，但不读取或复用B的位姿、地图和回环结果。"""
    camera, frames = camera_frames_from_sequence(sequence)
    tracker = FeatureTracker(max_distance_px=max_distance_px)
    tracked_frames: list[TrackedCameraFrame] = []
    for frame in frames:
        step = tracker.update(frame)
        tracked_frames.append(
            TrackedCameraFrame(
                timestamp=frame.timestamp,
                pixels=frame.pixels,
                track_ids=step.track_ids,
                event_indices=frame.event_indices,
            )
        )
    tracks = {
        int(track_id): tuple(observations)
        for track_id, observations in tracker.tracks.items()
    }
    return VisualTrackData(camera, tuple(tracked_frames), tracks)


def load_visual_tracks(directory, *, max_distance_px: float = 45.0) -> VisualTrackData:
    """从共享序列加载可供VIO使用的相机标定、帧和特征轨迹。"""
    return visual_tracks_from_sequence(
        load_sequence(directory),
        max_distance_px=max_distance_px,
    )


def visual_tracks_from_images(directory, camera, *, start: int = 0, stop: int | None = None,
                              scale: int = 1, **options) -> VisualTrackData:
    """用 B 线的真实图像前端产出 C 线要的轨迹数据。

    与 visual_tracks_from_sequence 的区别只在像素来源：这里读图像文件，
    跨帧对应由描述子匹配给出。event_indices 记的是该特征在本帧的行号，
    不是仿真事件流的下标。
    """
    frames = load_image_frames(directory, start=start, stop=stop, scale=scale, **options)
    tracker = ImageFeatureTracker()
    tracked_frames: list[TrackedCameraFrame] = []
    for frame in frames:
        step = tracker.update(frame)
        tracked_frames.append(
            TrackedCameraFrame(
                timestamp=frame.timestamp,
                pixels=frame.pixels,
                track_ids=step.track_ids,
                event_indices=np.arange(len(frame.pixels), dtype=np.intp),
            )
        )
    tracks = {
        int(track_id): tuple(observations)
        for track_id, observations in tracker.tracks.items()
    }
    return VisualTrackData(camera, tuple(tracked_frames), tracks)
