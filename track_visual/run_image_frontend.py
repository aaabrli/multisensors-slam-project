"""在真实图像上跑 B 线的图像前端，报告跟踪与光流统计。

几何仍是平面模型（见 README 的限制说明），本脚本只回答「前端通不通」：
每帧检测到多少特征、相邻帧匹配上多少、光流有多大、与真值位移是否同量级。
真值位移用来给光流标定「每米多少像素」，不参与任何估计。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .camera_data import PROJECT
from .image_frontend import ImageFeatureTracker, frame_from_image, load_gray, read_image_times


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="真实图像前端的跟踪与光流统计")
    parser.add_argument("--data", default=str(PROJECT / "data" / "ntu_viral" / "eee_03" / "image_0"))
    parser.add_argument("--start", type=int, default=0, help="起始帧号")
    parser.add_argument("--stop", type=int, default=200, help="结束帧号（不含）")
    parser.add_argument("--step", type=int, default=1, help="帧间隔，用来放大基线")
    parser.add_argument("--scale", type=int, default=1, help="降采样倍数")
    parser.add_argument("--max-features", type=int, default=400)
    parser.add_argument("--gt", default=None, help="真值 gt.tum，缺省取图像目录上一级的 gt.tum")
    parser.add_argument("--out", default=None, help="统计结果写入的 JSON 路径")
    return parser.parse_args(argv)


def load_ground_truth(path):
    """读 TUM 格式真值，返回 (时间戳, 位置) 或 None。"""
    if path is None or not Path(path).exists():
        return None
    table = np.loadtxt(path)
    return table[:, 0], table[:, 1:4]


def nearest_position(stamps, positions, stamp):
    return positions[int(np.argmin(np.abs(stamps - stamp)))]


def run(directory, *, start=0, stop=None, step=1, scale=1, max_features=400, gt_path=None):
    """逐帧跑前端，返回每帧统计与汇总。"""
    paths, times = read_image_times(directory)
    limit = len(paths) if stop is None else min(int(stop), len(paths))
    indices = list(range(int(start), limit, int(step)))
    if len(indices) < 2:
        raise ValueError("至少需要两帧图像")
    truth = load_ground_truth(gt_path)

    tracker = ImageFeatureTracker()
    previous = None
    previous_index = None
    rows = []
    for index in indices:
        image = load_gray(paths[index], scale=scale)
        frame = frame_from_image(float(times[index]), image, previous=previous,
                                 max_features=max_features)
        tracker.update(frame)
        linked = np.flatnonzero(frame.source_index >= 0)
        if linked.size:
            offset = previous.pixels[frame.source_index[linked]] - frame.pixels[linked]
            flow = np.linalg.norm(offset, axis=1)
        else:
            flow = np.empty(0)
        row = {
            "index": index,
            "time": float(times[index]),
            "features": int(len(frame.pixels)),
            "matches": int(linked.size),
            "flow_median_px": float(np.median(flow)) if flow.size else 0.0,
            "flow_p90_px": float(np.percentile(flow, 90)) if flow.size else 0.0,
        }
        if truth is not None and previous_index is not None:
            move = (nearest_position(*truth, times[index])[:2]
                    - nearest_position(*truth, times[previous_index])[:2])
            row["gt_move_m"] = float(np.linalg.norm(move))
        rows.append(row)
        previous, previous_index = frame, index

    features = np.array([row["features"] for row in rows])
    matches = np.array([row["matches"] for row in rows])
    summary = {
        "directory": str(directory),
        "frames": len(rows),
        "step": int(step),
        "scale": int(scale),
        "track_count": len(tracker.tracks),
        "feature_median": float(np.median(features)),
        "feature_min": int(features.min()),
        "match_median": float(np.median(matches)),
        "match_min": int(matches.min()),
        "match_ratio_median": float(np.median(matches / np.maximum(features, 1))),
        "flow_median_px": float(np.median([row["flow_median_px"] for row in rows])),
    }
    measured = [row for row in rows if row.get("gt_move_m", 0.0) > 0.05 and row["matches"] > 0]
    if measured:
        per_metre = [row["flow_median_px"] / row["gt_move_m"] for row in measured]
        summary["frames_moving"] = len(measured)
        summary["gt_move_median_m"] = float(np.median([row["gt_move_m"] for row in measured]))
        summary["pixels_per_metre_median"] = float(np.median(per_metre))
    return rows, summary


def main(argv=None):
    args = parse_args(argv)
    directory = Path(args.data)
    gt_path = args.gt or (directory.parent / "gt.tum")
    rows, summary = run(directory, start=args.start, stop=args.stop, step=args.step,
                        scale=args.scale, max_features=args.max_features, gt_path=gt_path)
    for row in rows:
        if row["index"] % max(1, len(rows) // 8) == 0 or row is rows[-1]:
            move = row.get("gt_move_m")
            text = f"{move:.3f} m" if move is not None else "无真值"
            print(f"帧 {row['index']:5d} 特征 {row['features']:4d} 匹配 {row['matches']:4d} "
                  f"光流中位 {row['flow_median_px']:6.2f} px 真值位移 {text}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
