"""跟踪完成后独立评分并绘图。真值仅在此脚本的评估阶段读取。"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
import numpy as np

from .camera_data import PROJECT, load_camera_frames
from .feature_tracker import FeatureTracker
from slam_platform import load_associations


def score_pairs(frames, steps, associations):
    """以相邻帧间共视的真值路标为召回率分母。"""
    scores = []
    for prev, frame, step in zip(frames[:-1], frames[1:], steps[1:], strict=True):
        prev_labels = associations[prev.event_indices]
        labels = associations[frame.event_indices]
        rows, cols = step.matches.T
        correct = (prev_labels[rows] >= 0) & (prev_labels[rows] == labels[cols])
        shared = np.intersect1d(prev_labels[prev_labels >= 0], labels[labels >= 0])
        scores.append((correct, len(shared)))
    return scores


def plot_matches(path, camera, frames, steps, scores):
    # 优先展示有误匹配的一对帧，便于诊断像素距离门限的局限。
    index = max(range(len(scores)), key=lambda i: (np.count_nonzero(~scores[i][0]), len(scores[i][0])))
    prev, curr = frames[index:index + 2]
    correct = scores[index][0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for axis, frame in zip(axes, (prev, curr), strict=True):
        axis.scatter(*frame.pixels.T, color="#334155", s=18, zorder=5)
        axis.set(xlim=(0, camera.width), ylim=(camera.height, 0),
                 xlabel="u (px)", title=f"t = {frame.timestamp:.1f} s")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("v (px)")
    for (row, col), ok in zip(steps[index + 1].matches, correct, strict=True):
        fig.add_artist(ConnectionPatch(
            prev.pixels[row], curr.pixels[col], "data", "data",
            axesA=axes[0], axesB=axes[1], color="#0072B2" if ok else "#D55E00",
            alpha=0.65, linewidth=1.1,
        ))
    fig.legend(handles=[
        Line2D([], [], color="#0072B2", label="Correct match"),
        Line2D([], [], color="#D55E00", label="Wrong match"),
    ], loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(bottom=0.22, wspace=0.13)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return index


def plot_statistics(path, frames, steps, scores, lengths):
    times = [frame.timestamp for frame in frames]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 5.3), layout="constrained")
    axes[0].plot(times, [len(frame.pixels) for frame in frames], label="Observations", color="#0072B2")
    axes[0].plot(times[1:], [len(step.matches) for step in steps[1:]],
                 label="Matches", color="#009E73", alpha=0.8)
    wrong = np.array([len(ok) - np.count_nonzero(ok) for ok, _ in scores])
    axes[0].scatter(np.asarray(times[1:])[wrong > 0], wrong[wrong > 0],
                    label="Wrong matches", color="#D55E00", s=10, zorder=4)
    axes[0].legend(loc="upper right", ncols=3, fontsize=8)
    axes[0].set(xlabel="Time (s)", ylabel="Points per frame")
    axes[0].grid(alpha=0.2)
    distinct, counts = np.unique(lengths, return_counts=True)
    axes[1].scatter(distinct, counts, s=18, color="#0072B2")
    axes[1].set(xscale="log", yscale="log", xlabel="Track length (observations)", ylabel="Tracks")
    axes[1].grid(alpha=0.2, which="both")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(directory, out, max_distance_px):
    camera, frames = load_camera_frames(directory)
    if len(frames) < 2:
        raise ValueError("相邻帧评估至少需要两帧")
    tracker = FeatureTracker(max_distance_px)
    steps = [tracker.update(frame) for frame in frames]

    # 跟踪结束后才读取关联标签，ID 保持为跟踪器自己的 ID。
    associations = load_associations(directory)
    scores = score_pairs(frames, steps, associations)
    lengths = [len(track) for track in tracker.tracks.values()]
    observations = [len(frame.pixels) for frame in frames]
    matches = sum(len(ok) for ok, _ in scores)
    correct = sum(int(np.count_nonzero(ok)) for ok, _ in scores)
    possible = sum(shared for _, shared in scores)

    out.mkdir(parents=True, exist_ok=True)
    example = plot_matches(out / f"{directory.name}_matches.png", camera, frames, steps, scores)
    plot_statistics(out / f"{directory.name}_tracking.png", frames, steps, scores, lengths)
    wrong_example = []
    for row, col in steps[example + 1].matches[~scores[example][0]]:
        prev, curr = frames[example:example + 2]
        wrong_example.append({
            "distance_px": float(np.linalg.norm(prev.pixels[row] - curr.pixels[col])),
            "landmark_ids": [int(associations[prev.event_indices[row]]),
                             int(associations[curr.event_indices[col]])],
        })
    return {
        "sequence": directory.name, "gate_px": max_distance_px,
        "frames": len(frames), "empty_frames": observations.count(0),
        "points": sum(observations), "mean_points_per_frame": float(np.mean(observations)),
        "max_points_per_frame": max(observations),
        "matches": matches, "correct": correct, "possible": possible,
        "precision": correct / matches if matches else None,
        "recall": correct / possible if possible else None,
        "tracks": len(lengths), "median_track_len": float(np.median(lengths)) if lengths else None,
        "mean_track_len": float(np.mean(lengths)) if lengths else None,
        "max_track_len": max(lengths, default=0),
        "example_times": [frames[example].timestamp, frames[example + 1].timestamp],
        "wrong_example": wrong_example,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequences", nargs="*", type=Path, default=[
        PROJECT / "data" / "loop_seed0_ideal", PROJECT / "data" / "loop_seed0",
    ])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--gate-px", type=float, default=12.0)
    args = parser.parse_args()
    for directory in args.sequences:
        print(json.dumps(evaluate(directory, args.out, args.gate_px)))


if __name__ == "__main__":
    main()
