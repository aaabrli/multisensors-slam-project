"""真实灰度图的角点检测与跨帧匹配前端。

仿真前端（`camera_data.py`）直接从事件流里拿到像素点；真实数据集只给图像文件。
本模块补上「从图像里产生可跨帧对应的像素点」这一步，只用 numpy 与 Pillow。
检出的特征按响应降序排列，跨帧对应关系由描述子匹配给出。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .camera_data import CameraFrame
from .camera_model import CameraModel
from .feature_tracker import TrackObservation, TrackingStep

DEFAULT_MAX_FEATURES = 400  # 每帧最多保留的角点数
DEFAULT_MIN_DISTANCE = 9.0  # 抑制半径，单位为像素
DEFAULT_QUALITY = 0.01  # 响应门限占最大响应的比例
DEFAULT_BORDER = 8  # 距画幅边界小于该值的角点丢弃，单位为像素
DEFAULT_PATCH_RADIUS = 6  # 描述子方窗半径，单位为像素
DEFAULT_MAX_DISPLACEMENT = 60.0  # 搜索半径，单位为像素
DEFAULT_MIN_SIMILARITY = 0.85  # 归一化描述子余弦门限
DEFAULT_RATIO = 0.85  # 最近与次近描述子距离之比的门限


def load_gray(path, *, scale=1):
    """读入单通道图像，返回 float32 灰度（0–255）。scale 为整数降采样倍数。"""
    from PIL import Image

    if int(scale) != scale or scale < 1:
        raise ValueError("scale 必须是不小于 1 的整数")
    with Image.open(path) as image:
        if image.mode != "L":
            image = image.convert("L")
        array = np.asarray(image, dtype=np.float32)
    scale = int(scale)
    if scale > 1:
        rows = array.shape[0] // scale * scale
        cols = array.shape[1] // scale * scale
        array = array[:rows, :cols].reshape(rows // scale, scale, cols // scale, scale).mean(axis=(1, 3))
    return np.ascontiguousarray(array)


def _box_sum(image, radius):
    """半径 radius 的方形窗口和，用积分图 O(1) 完成，边界按反射补齐。"""
    padded = np.pad(image, radius, mode="reflect")
    integral = np.pad(np.cumsum(np.cumsum(padded, axis=0), axis=1), ((1, 0), (1, 0)))
    size = 2 * radius + 1
    height, width = image.shape
    return (integral[size:, size:] - integral[:-size, size:]
            - integral[size:, :-size] + integral[:-size, :-size])


def gaussian_blur(image, sigma):
    """可分离高斯模糊，用反射补齐边界。"""
    if sigma <= 0:
        return image
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="reflect")
    rows = np.zeros_like(image)
    for index, weight in enumerate(kernel):
        rows += weight * padded[:, index:index + image.shape[1]]
    padded = np.pad(rows, ((radius, radius), (0, 0)), mode="reflect")
    result = np.zeros_like(image)
    for index, weight in enumerate(kernel):
        result += weight * padded[index:index + image.shape[0], :]
    return result


def corner_response(image, *, method="shi-tomasi", window=3, k=0.04, sigma=1.0):
    """返回角点响应图。shi-tomasi 用较小特征值，harris 用 det - k·tr²。"""
    smoothed = gaussian_blur(image, sigma)
    ix = np.zeros_like(smoothed)
    iy = np.zeros_like(smoothed)
    ix[:, 1:-1] = (smoothed[:, 2:] - smoothed[:, :-2]) / 2.0
    iy[1:-1, :] = (smoothed[2:, :] - smoothed[:-2, :]) / 2.0
    sxx = _box_sum(ix * ix, window)
    syy = _box_sum(iy * iy, window)
    sxy = _box_sum(ix * iy, window)
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    if method == "harris":
        return det - k * trace * trace
    if method == "shi-tomasi":
        return 0.5 * (trace - np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0)))
    raise ValueError(f"未知的角点响应方法 {method!r}")


def detect_corners(image, *, method="shi-tomasi", window=3, k=0.04, sigma=1.0,
                   max_features=DEFAULT_MAX_FEATURES, min_distance=DEFAULT_MIN_DISTANCE,
                   quality=DEFAULT_QUALITY, border=DEFAULT_BORDER):
    """返回 (pixels, scores)：pixels 为 (N, 2) 的 (x, y)，按响应降序。"""
    response = corner_response(image, method=method, window=window, k=k, sigma=sigma)
    height, width = response.shape
    if border > 0:
        edge = min(border, max(0, min(height, width) // 2 - 1))
        response[:edge, :] = 0.0
        response[-edge:, :] = 0.0
        response[:, :edge] = 0.0
        response[:, -edge:] = 0.0
    peak = float(response.max()) if response.size else 0.0
    threshold = max(quality * peak, 1e-9)
    rows, cols = np.nonzero(response >= threshold)
    if rows.size == 0:
        return np.empty((0, 2), dtype=float), np.empty(0, dtype=float)
    scores = response[rows, cols]
    order = np.argsort(-scores, kind="stable")
    cell = max(1, int(round(min_distance)))
    cells_h = int(np.ceil(height / cell))
    cells_w = int(np.ceil(width / cell))
    occupied = np.zeros((cells_h, cells_w), dtype=bool)
    kept = []
    for index in order:
        row, col = rows[index], cols[index]
        cell_row, cell_col = row // cell, col // cell
        if occupied[max(cell_row - 1, 0):cell_row + 2, max(cell_col - 1, 0):cell_col + 2].any():
            continue
        occupied[cell_row, cell_col] = True
        kept.append(index)
        if len(kept) >= max_features:
            break
    kept = np.array(kept, dtype=np.intp)
    pixels = np.column_stack([cols[kept], rows[kept]]).astype(float)
    return pixels, scores[kept]


def extract_descriptors(image, pixels, *, radius=DEFAULT_PATCH_RADIUS):
    """返回 (N, D) 的单位向量描述子：方窗去均值后除范数，对亮度变化不变。"""
    if len(pixels) == 0:
        return np.empty((0, (2 * radius + 1) ** 2), dtype=np.float32)
    rounded = np.round(np.asarray(pixels, dtype=float)).astype(np.intp)
    height, width = image.shape
    if np.any((rounded[:, 0] < 0) | (rounded[:, 0] >= width)
              | (rounded[:, 1] < 0) | (rounded[:, 1] >= height)):
        raise ValueError("特征点坐标超出画幅")
    # 先按半径反射补齐，滑动窗的下标就等于窗口中心，边界点也有完整窗口。
    padded = np.pad(image, radius, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2 * radius + 1, 2 * radius + 1))
    patches = np.asarray(windows[rounded[:, 1], rounded[:, 0]], dtype=np.float32)
    flat = patches.reshape(len(pixels), -1)
    flat -= flat.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    return flat / np.maximum(norm, 1e-6)


def match_descriptors(previous_pixels, previous_descriptors, current_pixels, current_descriptors, *,
                      max_displacement=DEFAULT_MAX_DISPLACEMENT,
                      min_similarity=DEFAULT_MIN_SIMILARITY, ratio=DEFAULT_RATIO):
    """返回 (M, 2) 的 (上一帧行号, 当前帧行号) 配对，只保留互相最优且比值达标的配对。"""
    empty = np.empty((0, 2), dtype=np.intp)
    if not np.isfinite(max_displacement) or max_displacement <= 0:
        raise ValueError("搜索半径必须为有限正数")
    if len(previous_pixels) == 0 or len(current_pixels) == 0:
        return empty
    delta = np.asarray(previous_pixels, float)[:, None, :] - np.asarray(current_pixels, float)[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    rows, cols = np.nonzero(distance <= max_displacement)
    if rows.size == 0:
        return empty
    similarity = np.einsum("nd,nd->n", previous_descriptors[rows], current_descriptors[cols])
    keep = similarity >= min_similarity
    rows, cols, similarity = rows[keep], cols[keep], similarity[keep]
    if rows.size == 0:
        return empty

    # 每个上一帧特征的最优与次优：先按行分组，同组内相似度降序。
    order = np.lexsort((-similarity, rows))
    sorted_rows = rows[order]
    sorted_similarity = similarity[order]
    start = np.r_[0, np.flatnonzero(sorted_rows[1:] != sorted_rows[:-1]) + 1]
    sizes = np.diff(np.r_[start, sorted_rows.size])
    best = order[start]
    second = np.where(sizes > 1, sorted_similarity[np.minimum(start + 1, sorted_similarity.size - 1)],
                      -np.inf)

    # 互相最优：该当前帧特征的最优来源必须是这个上一帧特征。
    order_columns = np.lexsort((-similarity, cols))
    sorted_cols = cols[order_columns]
    start_columns = np.r_[0, np.flatnonzero(sorted_cols[1:] != sorted_cols[:-1]) + 1]
    best_source = np.full(len(current_pixels), -1, dtype=np.intp)
    best_source[sorted_cols[start_columns]] = rows[order_columns[start_columns]]

    best_row, best_col = rows[best], cols[best]
    best_similarity = sorted_similarity[start]
    mutual = best_source[best_col] == best_row
    best_distance = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * best_similarity))
    second_distance = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * second))
    unambiguous = best_distance < ratio * second_distance
    accepted = mutual & unambiguous
    pairs = np.column_stack([best_row[accepted], best_col[accepted]])
    return pairs[np.argsort(pairs[:, 0], kind="stable")]


@dataclass(frozen=True, eq=False)
class ImageFrame:
    """一帧真实图像检出的特征点，以及它们与上一帧特征的对应关系。

    pixels 为 (N, 2) 的 (x, y)，按响应降序；source_index 是上一帧特征的行号，未匹配为 -1。
    """

    timestamp: float
    pixels: np.ndarray
    response: np.ndarray
    descriptors: np.ndarray
    source_index: np.ndarray

    def as_camera_frame(self):
        """转成仿真前端用的 CameraFrame；event_indices 用本帧特征序号。"""
        return CameraFrame(
            timestamp=self.timestamp,
            pixels=self.pixels,
            event_indices=np.arange(len(self.pixels), dtype=np.intp),
        )


def frame_from_image(timestamp, image, *, previous=None, method="shi-tomasi", window=3, k=0.04,
                     sigma=1.0, max_features=DEFAULT_MAX_FEATURES, min_distance=DEFAULT_MIN_DISTANCE,
                     quality=DEFAULT_QUALITY, border=DEFAULT_BORDER, patch_radius=DEFAULT_PATCH_RADIUS,
                     max_displacement=DEFAULT_MAX_DISPLACEMENT, min_similarity=DEFAULT_MIN_SIMILARITY,
                     ratio=DEFAULT_RATIO):
    """检出角点，并与上一帧的描述子匹配，返回带对应关系的 ImageFrame。"""
    pixels, scores = detect_corners(
        image, method=method, window=window, k=k, sigma=sigma, max_features=max_features,
        min_distance=min_distance, quality=quality, border=border,
    )
    descriptors = extract_descriptors(image, pixels, radius=patch_radius)
    source = np.full(len(pixels), -1, dtype=np.intp)
    if previous is not None and len(pixels) and len(previous.pixels):
        pairs = match_descriptors(
            previous.pixels, previous.descriptors, pixels, descriptors,
            max_displacement=max_displacement, min_similarity=min_similarity, ratio=ratio,
        )
        source[pairs[:, 1]] = pairs[:, 0]
    return ImageFrame(timestamp, pixels, scores, descriptors, source)


def read_image_times(directory):
    """读 times.csv（表头为 idx,t,filename），返回 (paths, times)，按时间升序。"""
    directory = Path(directory)
    entries = []
    with (directory / "times.csv").open(encoding="utf-8") as stream:
        header = stream.readline().strip().split(",")
        if header[:2] != ["idx", "t"]:
            raise ValueError(f"times.csv 表头应为 idx,t,filename，实际为 {header}")
        for line in stream:
            if not line.strip():
                continue
            parts = line.strip().split(",")
            if len(parts) != 3:
                raise ValueError(f"times.csv 行应为三列，实际为 {line!r}")
            try:
                index = int(parts[0])
            except ValueError as error:
                raise ValueError(f"times.csv 第一列应为整数序号，实际为 {parts[0]!r}") from error
            if index != len(entries):
                raise ValueError(f"times.csv 序号应为 0 起的连续整数，第 {len(entries) + 1} 行是 {index}")
            entries.append((float(parts[1]), directory / parts[2]))
    entries.sort(key=lambda item: item[0])
    times = np.array([time for time, _ in entries], dtype=float)
    if len(times) > 1 and not np.all(np.diff(times) > 0):
        raise ValueError("图像时间戳必须严格递增")
    return [path for _, path in entries], times


def load_image_frames(directory, *, start=0, stop=None, scale=1, **options):
    """按时间顺序读入图像并组帧，返回 ImageFrame 列表。"""
    paths, times = read_image_times(directory)
    stop = len(paths) if stop is None else min(int(stop), len(paths))
    frames = []
    previous = None
    for index in range(int(start), stop):
        image = load_gray(paths[index], scale=scale)
        frame = frame_from_image(times[index], image, previous=previous, **options)
        frames.append(frame)
        previous = frame
    return frames


class ImageFeatureTracker:
    """按前端给出的对应关系延续轨迹，接口与仿真用的 FeatureTracker 一致。"""

    def __init__(self):
        self.tracks: dict[int, list[TrackObservation]] = {}
        self._previous_ids = np.empty(0, dtype=np.intp)
        self._previous_timestamp = None

    def update(self, frame) -> TrackingStep:
        if self._previous_timestamp is not None and frame.timestamp <= self._previous_timestamp:
            raise ValueError("跟踪帧的时间戳必须严格递增")
        count = len(frame.pixels)
        track_ids = np.full(count, -1, dtype=np.intp)
        if count and self._previous_ids.size:
            linked = frame.source_index >= 0
            matches = np.column_stack([frame.source_index[linked], np.flatnonzero(linked)])
            track_ids[matches[:, 1]] = self._previous_ids[matches[:, 0]]
        else:
            matches = np.empty((0, 2), dtype=np.intp)
        lost_ids = np.delete(self._previous_ids, matches[:, 0])
        new_rows = np.flatnonzero(track_ids < 0)
        # 按几何坐标发放新 ID，与仿真前端保持同一套确定规则。
        new_pixels = frame.pixels[new_rows]
        new_rows = new_rows[np.lexsort((new_pixels[:, 1], new_pixels[:, 0]))]
        new_ids = np.arange(len(self.tracks), len(self.tracks) + len(new_rows), dtype=np.intp)
        track_ids[new_rows] = new_ids
        for track_id in new_ids:
            self.tracks[int(track_id)] = []
        for row, (track_id, pixel) in enumerate(zip(track_ids, frame.pixels, strict=True)):
            self.tracks[int(track_id)].append(
                TrackObservation(frame.timestamp, np.asarray(pixel, dtype=float).copy(), row)
            )
        self._previous_ids = track_ids
        self._previous_timestamp = frame.timestamp
        return TrackingStep(track_ids.copy(), matches, new_ids, lost_ids)


def camera_model_from_camera_entry(entry, *, rate_hz, sigma_px=1.0, landmark_z_m=0.0, max_range_m=1000.0):
    """把数据集标定里的相机条目转成 B 线使用的 CameraModel。

    entry 需含 fx、fy、cx、cy、image_width、image_height、T_Body_Cam；
    机体到相机的位姿取 T_Body_Cam，landmark_z_m 是平面模型的假设高度。
    """
    transform = np.asarray(entry["T_Body_Cam"], dtype=float)
    if transform.shape != (4, 4):
        raise ValueError("T_Body_Cam 应为 4×4 齐次矩阵")
    return CameraModel(
        fx=float(entry["fx"]), fy=float(entry["fy"]), cx=float(entry["cx"]), cy=float(entry["cy"]),
        width=int(entry["image_width"]), height=int(entry["image_height"]),
        rate_hz=float(rate_hz), max_range_m=float(max_range_m), sigma_px=float(sigma_px),
        R_bc=transform[:3, :3].copy(), t_bc=transform[:3, 3].copy(),
        landmark_z=float(landmark_z_m),
    )


def load_image_camera(directory, *, camera_name=None, sigma_px=1.0, landmark_z_m=0.0):
    """按图像目录构造 B 线的 CameraModel：标定取同目录上一级 meta.json 的相机条目。

    图像频率由 times.csv 的中位间隔决定。landmark_z_m 是平面模型假设的路标高度，
    真实数据上它没有物理依据，只影响平面几何，不影响前端。
    """
    directory = Path(directory)
    meta_path = directory.parent / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"缺少标定文件 {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cameras = meta.get("cameras", {})
    name = camera_name or directory.name
    if name not in cameras:
        raise KeyError(f"meta.json 里没有相机 {name!r}")
    _, times = read_image_times(directory)
    if len(times) < 2:
        raise ValueError("至少需要两帧时间戳才能确定图像频率")
    rate_hz = 1.0 / float(np.median(np.diff(times)))
    return camera_model_from_camera_entry(
        cameras[name], rate_hz=rate_hz, sigma_px=sigma_px, landmark_z_m=landmark_z_m,
    )
