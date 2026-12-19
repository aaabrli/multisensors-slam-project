"""读 `data/ntu_viral/<序列>/`（本项目由官方 bag 转出来的 NTU VIRAL 数据）。

数据本身的口径见 `data/ntu_viral/README.md`：
机体坐标是 FRD（x 前、y 右、z 下），点云在各自激光系下，真值是 Leica 棱镜位置（本地 z 朝上）。
本模块在读入处做一次换算，把机体坐标统一成 **FLU**（x 前、y 左、z 上），
这样后面所有代码都活在「z 朝上的右手系」里，与真值同向。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

# 机体 FRD → FLU：翻 y、翻 z（det = +1，是真旋转）
FRD_TO_FLU = np.diag([1.0, -1.0, -1.0])
ROOT = Path(__file__).resolve().parents[2]


def load_meta(data_dir: str | Path) -> dict:
    path = Path(data_dir) / "meta.json"
    if not path.is_file():
        raise FileNotFoundError(f"没有 meta.json：{path}（先用 scripts/ntuviral_bag_to_dataset.py 转数据）")
    return json.loads(path.read_text(encoding="utf-8"))


def lidar_dir(data_dir: str | Path) -> Path:
    return Path(data_dir)


def lidar_records(data_dir: str | Path, kind: str = "horz") -> np.ndarray:
    """每帧的 (idx, t, start_point, num_points)。"""
    path = Path(data_dir) / f"lidar_{kind}_index.csv"
    if not path.is_file():
        raise FileNotFoundError(f"没有 {path.name}；转换时用 --lidar {kind} 或 --lidar both")
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return np.asarray([[int(r["idx"]), float(r["t"]), int(r["start_point"]), int(r["num_points"])]
                       for r in rows], dtype=float)


def read_lidar_frame(data_dir: str | Path, kind: str, start: int, count: int,
                     to_flu: bool = True) -> np.ndarray:
    """读一帧点云，返回 (count, 3) float64。"""
    path = Path(data_dir) / f"lidar_{kind}.bin"
    mm = np.memmap(path, dtype=np.float32, mode="r", offset=int(start) * 16, shape=(int(count), 4))
    pts = np.asarray(mm[:, :3], dtype=np.float64)
    del mm
    if to_flu:
        pts = pts @ FRD_TO_FLU.T
    return pts


def iter_lidar(data_dir: str | Path, kind: str = "horz", t0: float | None = None,
               t1: float | None = None, to_flu: bool = True, stride: int = 1):
    """逐帧产出 (idx, t, points)。

    t0/t1 是绝对时间（秒，bag 时间戳），用来只取与真值重叠的区间。
    """
    recs = lidar_records(data_dir, kind)
    for i in range(0, recs.shape[0], max(1, int(stride))):
        idx, t, start, count = recs[i]
        if t0 is not None and t < t0:
            continue
        if t1 is not None and t > t1:
            continue
        yield int(idx), float(t), read_lidar_frame(data_dir, kind, int(start), int(count), to_flu)


def lidar_points_file(data_dir: str | Path, kind: str = "horz") -> Path:
    return Path(data_dir) / f"lidar_{kind}.bin"


def imu_arrays(data_dir: str | Path) -> dict:
    """imu.csv → dict(t, w, a, q)。w/ a 是机体 FRD 下的 rad/s 与 m/s^2；q 是 body→NED。"""
    path = Path(data_dir) / "imu.csv"
    if not path.is_file():
        raise FileNotFoundError(f"没有 {path.name}；转换时加 --imu vector")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return {
        "t": data[:, 0],
        "w": data[:, 1:4],
        "a": data[:, 4:7],
        "q": data[:, 7:11],  # qx qy qz qw
    }


def read_tum(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """读 TUM 轨迹：返回 (times (N,), poses (N,4,4))。"""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append([float(v) for v in line.split()])
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or data.shape[1] < 8:
        raise ValueError(f"TUM 轨迹格式不对：{path}")
    times = data[:, 0]
    poses = np.tile(np.eye(4), (data.shape[0], 1, 1))
    poses[:, :3, 3] = data[:, 1:4]
    from .se3 import quat_to_matrix  # 延迟导入，避免循环依赖
    poses[:, :3, :3] = quat_to_matrix(data[:, 4:8])
    return times, poses


def load_gt(data_dir: str | Path, name: str = "gt.tum") -> tuple[np.ndarray, np.ndarray]:
    """真值：Leica 棱镜位置（z 朝上），没有姿态（四元数恒为单位）。"""
    return read_tum(Path(data_dir) / name)


def t_body_prism(data_dir: str | Path) -> np.ndarray:
    """官方杆臂，转成 FLU（原来 z=-0.273 在 FRD 里是「棱镜在机体上方 0.27 m」）。"""
    meta = load_meta(data_dir)
    t = np.asarray(meta["ground_truth"]["prism"]["t_body_prism_m"], dtype=float)
    return FRD_TO_FLU @ t


def camera(data_dir: str | Path, which: str = "image_0") -> dict:
    return load_meta(data_dir)["cameras"][which]


def stereo_baseline_m(data_dir: str | Path) -> float:
    """两目相机在机体 y 方向的间距（左目在 y=-0.124，右目应在其右侧）。"""
    l = np.asarray(load_meta(data_dir)["cameras"]["image_0"]["T_Body_Cam"], dtype=float)[:3, 3]
    r = np.asarray(load_meta(data_dir)["cameras"]["image_1"]["T_Body_Cam"], dtype=float)[:3, 3]
    return float(np.linalg.norm(l - r))
