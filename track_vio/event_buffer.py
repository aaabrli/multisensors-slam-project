"""多率事件缓冲，以及相机帧之间的 IMU 窗口整理。"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import heapq
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


TIME_TOLERANCE = 1e-9
DEFAULT_PRIORITY = {
    "imu": 0,
    "wheel_odom": 1,
    "lidar_rb": 2,
    "cam_px": 3,
}


@dataclass(frozen=True)
class Event:
    """一条已进入缓冲区的传感器事件。"""

    t: float
    sensor_id: str
    payload: Any


class EventBuffer:
    """按 ``(时间, 传感器优先级, 到达顺序)`` 管理多率事件。

    ``nearest`` 按任务书约定实现为零阶保持，只返回查询时刻之前最近的
    测量；``linear`` 需要查询时刻左右两条已经放入缓冲区的数值测量。
    """

    def __init__(
        self,
        priority: Mapping[str, int] | None = None,
        *,
        tolerance: float = TIME_TOLERANCE,
    ) -> None:
        self.priority = dict(DEFAULT_PRIORITY if priority is None else priority)
        if len(set(self.priority.values())) != len(self.priority):
            raise ValueError("不同 sensor_id 的优先级必须互不相同")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("时间容差必须是有限非负数")
        self.tolerance = float(tolerance)
        self._pending: list[tuple[float, int, int, Event]] = []
        self._by_sensor: dict[str, list[Event]] = {}
        self._last_push_t = -np.inf
        self._sequence = 0

    def _rank(self, sensor_id: str) -> int:
        if sensor_id in self.priority:
            return int(self.priority[sensor_id])
        return max(self.priority.values(), default=-1) + 1

    def push(self, t: float, sensor_id: str, payload: Any) -> None:
        """加入事件；输入时间必须单调不减，容差内视为同一时刻。"""
        t = float(t)
        if not np.isfinite(t):
            raise ValueError("事件时间必须是有限浮点秒")
        if not isinstance(sensor_id, str) or not sensor_id:
            raise ValueError("sensor_id 必须是非空字符串")
        if t < self._last_push_t - self.tolerance:
            raise ValueError("push 的事件时间必须单调不减")
        if np.isfinite(self._last_push_t) and abs(t - self._last_push_t) <= self.tolerance:
            t = self._last_push_t
        else:
            self._last_push_t = t

        event = Event(t=t, sensor_id=sensor_id, payload=payload)
        heapq.heappush(
            self._pending,
            (t, self._rank(sensor_id), self._sequence, event),
        )
        self._by_sensor.setdefault(sensor_id, []).append(event)
        self._sequence += 1

    def pop_until(self, t: float) -> list[Event]:
        """弹出且只弹出时间戳 ``<= t``（含容差）的事件。"""
        t = float(t)
        if not np.isfinite(t):
            raise ValueError("查询时间必须是有限浮点秒")
        result: list[Event] = []
        while self._pending and self._pending[0][0] <= t + self.tolerance:
            result.append(heapq.heappop(self._pending)[3])
        return result

    def latest_before(self, t: float, sensor_id: str) -> Event | None:
        """返回指定传感器在 ``t`` 之前（含容差）的最近事件。"""
        t = float(t)
        events = self._by_sensor.get(sensor_id, [])
        if not events:
            return None
        times = [event.t for event in events]
        index = bisect_right(times, t + self.tolerance) - 1
        return None if index < 0 else events[index]

    def interpolate(self, t: float, sensor_id: str, mode: str = "nearest") -> Any | None:
        """查询测量值；模式必须显式为 ``nearest`` 或 ``linear``。

        ``nearest`` 是零阶保持，不使用未来测量。``linear`` 使用查询时刻
        左右两条已入缓冲的数值测量；缺少任一侧时返回 ``None``。
        """
        if mode not in {"nearest", "linear"}:
            raise ValueError("mode 必须是 'nearest' 或 'linear'")
        latest = self.latest_before(t, sensor_id)
        if mode == "nearest":
            return None if latest is None else latest.payload

        events = self._by_sensor.get(sensor_id, [])
        if not events or latest is None:
            return None
        if abs(latest.t - float(t)) <= self.tolerance:
            return latest.payload
        times = [event.t for event in events]
        left_index = bisect_right(times, float(t) + self.tolerance) - 1
        right_index = left_index + 1
        if left_index < 0 or right_index >= len(events):
            return None
        left = events[left_index]
        right = events[right_index]
        span = right.t - left.t
        if span <= self.tolerance:
            return left.payload
        left_value = np.asarray(left.payload, dtype=float)
        right_value = np.asarray(right.payload, dtype=float)
        if left_value.shape != right_value.shape:
            raise ValueError("线性插值两侧 payload 形状必须一致")
        alpha = (float(t) - left.t) / span
        value = (1.0 - alpha) * left_value + alpha * right_value
        return float(value) if value.ndim == 0 else value

    def __len__(self) -> int:
        return len(self._pending)


@dataclass(frozen=True)
class ImuSample:
    """一条以采样区间右端为时间戳的 IMU 测量。"""

    t: float
    gyro: np.ndarray
    accel: np.ndarray

    def __post_init__(self) -> None:
        gyro = np.asarray(self.gyro, dtype=float).reshape(-1).copy()
        accel = np.asarray(self.accel, dtype=float).reshape(-1).copy()
        if gyro.shape != (3,) or accel.shape != (3,):
            raise ValueError("gyro 和 accel 都必须是三维向量")
        if not np.isfinite(self.t) or not np.all(np.isfinite(gyro)) or not np.all(np.isfinite(accel)):
            raise ValueError("IMU 时间和测量必须是有限数")
        object.__setattr__(self, "gyro", gyro)
        object.__setattr__(self, "accel", accel)


@dataclass(frozen=True)
class CameraFrame:
    """同一时间戳下的全部像素观测。"""

    t: float
    pixels: np.ndarray

    def __post_init__(self) -> None:
        pixels = np.asarray(self.pixels, dtype=float).reshape(-1, 2).copy()
        if not np.isfinite(self.t) or not np.all(np.isfinite(pixels)):
            raise ValueError("相机时间和像素必须是有限数")
        object.__setattr__(self, "pixels", pixels)


@dataclass(frozen=True)
class FrameInterval:
    """区间 (left.t, right.t] 内的 IMU；左右端是相机帧。"""

    left: CameraFrame
    right: CameraFrame
    imu: tuple[ImuSample, ...]

    @property
    def dt(self) -> float:
        return float(self.right.t - self.left.t)


def _check_event_order(events: Sequence[tuple[float, str, np.ndarray]]) -> None:
    previous = -np.inf
    for t, _, _ in events:
        t = float(t)
        if t < previous - TIME_TOLERANCE:
            raise ValueError("事件必须按时间单调不减排列")
        previous = t


def extract_imu(events: Iterable[tuple[float, str, np.ndarray]]) -> list[ImuSample]:
    """只提取 IMU 事件，保留三轴角速度和三轴比力。"""
    samples: list[ImuSample] = []
    for t, sensor_id, z in events:
        if sensor_id != "imu":
            continue
        value = np.asarray(z, dtype=float).reshape(-1)
        if value.shape != (6,):
            raise ValueError(f"t={t} 的 imu 测量应有 6 个分量，实际为 {value.shape[0]}")
        samples.append(ImuSample(float(t), value[:3], value[3:]))
    return samples


def group_camera_frames(events: Iterable[tuple[float, str, np.ndarray]]) -> list[CameraFrame]:
    """将同一时间戳下的多条 ``cam_px`` 合并成一帧。"""
    grouped: dict[float, list[np.ndarray]] = {}
    for t, sensor_id, z in events:
        if sensor_id != "cam_px":
            continue
        pixel = np.asarray(z, dtype=float).reshape(-1)
        if pixel.shape != (2,):
            raise ValueError(f"t={t} 的 cam_px 测量应有 2 个分量，实际为 {pixel.shape[0]}")
        grouped.setdefault(float(t), []).append(pixel.copy())
    return [CameraFrame(t, np.vstack(grouped[t])) for t in sorted(grouped)]


def build_frame_intervals(
    events: Sequence[tuple[float, str, np.ndarray]],
    *,
    initial_time: float | None = None,
) -> list[FrameInterval]:
    """构造相邻相机帧间的 IMU 窗口。

    ``initial_time`` 用来添加一个没有像素的起始帧。平台真值从 t=0
    开始，而第一帧相机观测在 t=0.1，因此纯惯性基线需要这个入口。
    """
    _check_event_order(events)
    buffer = EventBuffer()
    for t, sensor_id, payload in events:
        buffer.push(t, sensor_id, payload)
    ordered = buffer.pop_until(float(events[-1][0])) if events else []
    ordered_events = [(event.t, event.sensor_id, event.payload) for event in ordered]

    frames = group_camera_frames(ordered_events)
    if not frames:
        raise ValueError("事件中没有 cam_px，无法建立相机帧窗口")
    if initial_time is not None:
        t0 = float(initial_time)
        if t0 > frames[0].t + 1e-12:
            raise ValueError("initial_time 不能晚于第一帧相机")
        if t0 < frames[0].t - 1e-12:
            frames.insert(0, CameraFrame(t0, np.empty((0, 2), dtype=float)))

    imu = extract_imu(ordered_events)
    intervals: list[FrameInterval] = []
    cursor = 0
    for left, right in zip(frames[:-1], frames[1:]):
        if right.t <= left.t:
            raise ValueError("相机帧时间必须严格递增")
        while cursor < len(imu) and imu[cursor].t <= left.t + 1e-12:
            cursor += 1
        begin = cursor
        while cursor < len(imu) and imu[cursor].t <= right.t + 1e-12:
            cursor += 1
        window = tuple(imu[begin:cursor])
        if not window:
            raise ValueError(f"相机区间 ({left.t}, {right.t}] 内没有 IMU")
        intervals.append(FrameInterval(left, right, window))
    return intervals
