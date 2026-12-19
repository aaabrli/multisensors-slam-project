"""基于相邻帧像素距离的一对一特征跟踪。"""

from dataclasses import dataclass

import numpy as np

from .camera_data import CameraFrame


def match_pixels(previous, current, max_distance_px):
    """返回 (M, 2) 的前后帧行号对，先接受距离最近且双方空闲的候选。"""
    if not np.isfinite(max_distance_px) or max_distance_px <= 0:
        raise ValueError("匹配门限必须为有限正数")
    delta = previous[:, None, :] - current[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    rows, cols = np.nonzero(distance <= max_distance_px)

    # 距离并列时按两侧像素坐标排序，避免用输入行序解决可区分的并列。
    order = np.lexsort((current[cols, 1], current[cols, 0],
                        previous[rows, 1], previous[rows, 0], distance[rows, cols]))
    used_previous = np.zeros(len(previous), dtype=bool)
    used_current = np.zeros(len(current), dtype=bool)
    pairs = []
    for candidate in order:
        row, col = rows[candidate], cols[candidate]
        if not used_previous[row] and not used_current[col]:
            pairs.append((row, col))
            used_previous[row] = used_current[col] = True
    return np.array(pairs, dtype=np.intp).reshape(-1, 2)


@dataclass(frozen=True, eq=False)
class TrackObservation:
    timestamp: float
    pixel: np.ndarray
    event_index: int
    depth: float | None = None  # 相机系深度；无测深事件时为 None


@dataclass(frozen=True, eq=False)
class TrackingStep:
    track_ids: np.ndarray  # 按当前帧行序分配的 ID
    matches: np.ndarray  # (前一帧行号, 当前帧行号)
    new_ids: np.ndarray
    lost_ids: np.ndarray


class FeatureTracker:
    def __init__(self, max_distance_px=12.0):
        if not np.isfinite(max_distance_px) or max_distance_px <= 0:
            raise ValueError("匹配门限必须为有限正数")
        self.max_distance_px = max_distance_px
        self.tracks: dict[int, list[TrackObservation]] = {}
        self._previous: CameraFrame | None = None
        self._previous_ids = np.empty(0, dtype=np.intp)

    def update(self, frame: CameraFrame, *, matches=None) -> TrackingStep:
        """延续匹配到的轨迹，未匹配观测新建 ID，消失轨迹保留历史。

        matches 是已经算好的 (前一帧行号, 当前帧行号)。里程计在急转时先按预测
        运动把上一帧像素对齐，再把对齐后的配对传进来。
        """
        if self._previous is not None and frame.timestamp <= self._previous.timestamp:
            raise ValueError("跟踪帧的时间戳必须严格递增")

        if matches is None:
            previous_pixels = self._previous.pixels if self._previous is not None else np.empty((0, 2))
            matches = match_pixels(previous_pixels, frame.pixels, self.max_distance_px)
        else:
            matches = np.asarray(matches, dtype=np.intp).reshape(-1, 2)
        lost_ids = np.delete(self._previous_ids, matches[:, 0])
        track_ids = np.full(len(frame.pixels), -1, dtype=np.intp)
        track_ids[matches[:, 1]] = self._previous_ids[matches[:, 0]]

        new_rows = np.flatnonzero(track_ids < 0)
        # 按几何坐标发放新 ID；观测行号只用于索引本帧。
        new_pixels = frame.pixels[new_rows]
        new_rows = new_rows[np.lexsort((new_pixels[:, 1], new_pixels[:, 0]))]
        new_ids = np.arange(len(self.tracks), len(self.tracks) + len(new_rows), dtype=np.intp)
        track_ids[new_rows] = new_ids
        for track_id in new_ids:
            self.tracks[int(track_id)] = []
        depths = frame.depths if frame.depths is not None else [None] * len(frame.pixels)
        for track_id, pixel, event_index, depth in zip(
                track_ids, frame.pixels, frame.event_indices, depths, strict=True):
            depth = None if depth is None or not np.isfinite(depth) else float(depth)
            self.tracks[int(track_id)].append(
                TrackObservation(frame.timestamp, pixel.copy(), int(event_index), depth)
            )

        self._previous = frame
        self._previous_ids = track_ids
        return TrackingStep(track_ids.copy(), matches, new_ids, lost_ids)
