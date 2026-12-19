"""把 NTU VIRAL 序列 zip 里的 ROS 1 bag 转成本项目用的数据目录。

只读 bag，不写 bag。用纯 Python 的 `rosbags` 读，不需要装 ROS：
    py -3 -m pip install rosbags

典型用法（项目根目录）：
    py -3 scripts/ntuviral_bag_to_dataset.py --bag <extracted>/eee_03/eee_03.bag
    py -3 scripts/ntuviral_bag_to_dataset.py --bag <...> --cameras left --lidar horz \
        --start 30 --duration 20 --image-format jpg        # 短片段试跑

产物（默认 data/ntu_viral/eee_03/）：
    image_0/<idx:06d>.png    左目（ROS 话题 /left/image_raw）
    image_0/times.csv         idx, t, filename
    image_1/…                右目（/right/image_raw）
    lidar_horz.bin           每帧点云首尾相接，float32 (N,4)：x y z intensity
    lidar_horz_index.csv      idx, t, start_point, num_points
    lidar_vert.bin / lidar_vert_index.csv   垂直激光（同样是机体系下的点）
    imu.csv                  t, wx, wy, wz, ax, ay, az, qx, qy, qz, qw（/imu/imu，m/s^2 与 rad/s，姿态是 NED 参考的融合结果）
    calib/*.yaml             从 bag 同目录拷来的官方标定
    meta.json                话题、频率、内参、外参、杆臂、时间范围、真值区间

约定：
- 时间一律用消息自带的 `header.stamp`，单位秒（浮点）。
- 点云是激光坐标系下的 xyz，转到机体系要用 meta.json 里的 T_Body_Lidar。
- 图像是原始畸变图（mono8），去畸变参数在 meta.json 的 camera 里。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time as time_mod
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "ntu_viral" / "eee_03"

TOPIC_LEFT = "/left/image_raw"
TOPIC_RIGHT = "/right/image_raw"
TOPIC_LIDAR = {"horz": "/os1_cloud_node1/points", "vert": "/os1_cloud_node2/points"}
TOPIC_IMU = "/imu/imu"

# sensor_msgs/PointField datatype → numpy code
FIELD_DTYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


# --------------------------------------------------------------------------- 标定解析
def _scalar(text: str, key: str):
    m = re.search(rf"^\s*{re.escape(key)}:\s*([^\s#]+)", text, re.M)
    return m.group(1).strip() if m else None


def _matrix(text: str, key: str) -> np.ndarray | None:
    m = re.search(rf"{re.escape(key)}:\s*!!opencv-matrix(.*?)data:\s*\[(.*?)\]", text, re.S)
    if not m:
        return None
    nums = [float(x) for x in re.findall(r"[-+0-9.eE]+", m.group(2))]
    rows_m = re.search(r"rows:\s*(\d+)", m.group(1))
    cols_m = re.search(r"cols:\s*(\d+)", m.group(1))
    rows = int(rows_m.group(1)) if rows_m else 4
    cols = int(cols_m.group(1)) if cols_m else 4
    if len(nums) != rows * cols:
        raise ValueError(f"{key} 数据个数 {len(nums)} 与 {rows}x{cols} 不符")
    return np.asarray(nums, dtype=float).reshape(rows, cols)


def _floats(text: str, key: str) -> list[float]:
    return [float(x) for x in re.findall(rf"^\s*{re.escape(key)}:\s*([-+0-9.eE]+)", text, re.M)]


def parse_camera(text: str) -> dict:
    return {
        "image_width": int(_scalar(text, "image_width")),
        "image_height": int(_scalar(text, "image_height")),
        "model_type": _scalar(text, "model_type"),
        "distortion_model": _scalar(text, "distortion_model"),
        "fx": float(_scalar(text, "fx")),
        "fy": float(_scalar(text, "fy")),
        "cx": float(_scalar(text, "cx")),
        "cy": float(_scalar(text, "cy")),
        "k1": float(_scalar(text, "k1")),
        "k2": float(_scalar(text, "k2")),
        "p1": float(_scalar(text, "p1")),
        "p2": float(_scalar(text, "p2")),
        "T_Body_Cam": _matrix(text, "T_Body_Cam").tolist(),
        "t_shift_s": float(_scalar(text, "t_shift") or 0.0),
        "source": "官方 zip 内 camera_left/right.yaml（Kalibr 标定）",
    }


def parse_imu(text: str) -> dict:
    gyro = _floats(text, "gyro_std")
    return {
        "T_Body_Imu": _matrix(text, "T_Body_Imu").tolist(),
        "accel_std": float(_scalar(text, "accel_std")),
        "accel_random_walk": float(_scalar(text, "accel_rw")),
        "gyro_std": gyro[0] if gyro else None,
        "gyro_random_walk": gyro[1] if len(gyro) > 1 else None,
        "unit": "m/s^2, rad/s（2026-12-19 实测 |a| 中位数 9.64 m/s^2）",
    }


def parse_lidar(text: str) -> dict:
    return {
        "topic": _scalar(text, "pointcloud_topic").strip('"'),
        "vert_res": int(_scalar(text, "VERT_RES")),
        "horz_res": int(_scalar(text, "HORZ_RES")),
        "T_Body_Lidar": _matrix(text, "T_Body_Lidar").tolist(),
    }


def parse_prism(text: str) -> dict:
    T = _matrix(text, "T_Body_Prism")
    return {"T_Body_Prism": T.tolist(), "t_body_prism_m": T[:3, 3].tolist()}


# --------------------------------------------------------------------------- bag 读取
def pc_array(msg) -> np.ndarray:
    """PointCloud2 → float32 (N,4)：x y z intensity。"""
    names, formats, offsets = [], [], []
    for f in msg.fields:
        if f.count != 1:
            continue
        names.append(f.name)
        formats.append(FIELD_DTYPES[f.datatype])
        offsets.append(f.offset)
    if not {"x", "y", "z"} <= set(names):
        raise ValueError("点云缺少 x/y/z 字段")
    dtype = np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": msg.point_step})
    n = msg.width * msg.height
    raw = np.frombuffer(msg.data, dtype=dtype, count=n)
    out = np.empty((n, 4), dtype=np.float32)
    for i, axis in enumerate(("x", "y", "z")):
        out[:, i] = raw[axis]
    out[:, 3] = raw["intensity"] if "intensity" in names else 0.0
    return out


def stamp_s(header) -> float:
    return float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9


def copy_small(path: Path, dst: Path) -> None:
    dst.write_bytes(path.read_bytes())


# --------------------------------------------------------------------------- 主流程
def convert(args) -> int:
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    bag = Path(args.bag).expanduser().resolve()
    if not bag.is_file():
        print(f"找不到 bag：{bag}", file=sys.stderr)
        return 2
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    want = []
    if args.cameras in ("both", "left"):
        want.append(TOPIC_LEFT)
    if args.cameras in ("both", "right"):
        want.append(TOPIC_RIGHT)
    lidar_keys = []
    if args.lidar in ("both", "horz"):
        lidar_keys.append("horz")
    if args.lidar in ("both", "vert"):
        lidar_keys.append("vert")
    want += [TOPIC_LIDAR[k] for k in lidar_keys]
    if args.imu != "none":
        want.append(TOPIC_IMU)

    typestore = get_typestore(Stores.ROS1_NOETIC)
    cam_dirs = {TOPIC_LEFT: out / "image_0", TOPIC_RIGHT: out / "image_1"}
    for topic, d in cam_dirs.items():
        if topic in want:
            d.mkdir(parents=True, exist_ok=True)
    img_times = {topic: [] for topic in cam_dirs if topic in want}
    img_idx = {topic: 0 for topic in cam_dirs if topic in want}
    lidar_files = {k: (out / f"lidar_{k}.bin").open("wb") for k in lidar_keys}
    lidar_rows = {k: [] for k in lidar_keys}
    lidar_count = {k: 0 for k in lidar_keys}
    lidar_idx = {k: 0 for k in lidar_keys}
    imu_rows: list[tuple] = []

    t0 = time_mod.time()
    done = 0
    with Reader(bag) as reader:
        conns = []
        for topic in want:
            if topic not in reader.topics:
                print(f"警告：bag 里没有 {topic}，跳过", file=sys.stderr)
                continue
            conns.extend(reader.topics[topic].connections)
        start_ns = reader.start_time if args.start is None else reader.start_time + int(args.start * 1e9)
        stop_ns = None if args.duration is None else start_ns + int(args.duration * 1e9)
        for conn, _rec_ns, raw in reader.messages(connections=conns, start=start_ns, stop=stop_ns):
            topic = conn.topic
            msg = typestore.deserialize_ros1(raw, conn.msgtype)
            if topic == TOPIC_IMU:
                a, w, q = msg.linear_acceleration, msg.angular_velocity, msg.orientation
                if args.imu == "vector":
                    # 四元数也存下来：VectorNav 融合姿态（NED 参考），数据本身没有姿态真值
                    imu_rows.append((stamp_s(msg.header), w.x, w.y, w.z, a.x, a.y, a.z,
                                     q.x, q.y, q.z, q.w))
                continue
            if topic in cam_dirs:
                h, w = int(msg.height), int(msg.width)
                if msg.encoding != "mono8":
                    raise ValueError(f"图像编码是 {msg.encoding}，本脚本只处理 mono8")
                arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, w)
                idx = img_idx[topic]
                name = f"{idx:06d}.{'png' if args.image_format == 'png' else 'jpg'}"
                path = cam_dirs[topic] / name
                im = Image.fromarray(arr, mode="L")
                if args.image_format == "png":
                    im.save(path, format="PNG", compress_level=1)
                else:
                    im.save(path, format="JPEG", quality=args.jpeg_quality)
                img_times[topic].append((idx, stamp_s(msg.header), name))
                img_idx[topic] = idx + 1
                done += 1
                if args.progress and done % args.progress == 0:
                    print(f"  … 已处理 {done} 条图像/点云，{time_mod.time() - t0:.0f} s", flush=True)
                continue
            key = next(k for k, v in TOPIC_LIDAR.items() if v == topic)
            arr = pc_array(msg)
            idx = lidar_idx[key]
            lidar_rows[key].append((idx, stamp_s(msg.header), lidar_count[key], arr.shape[0]))
            lidar_files[key].write(arr.tobytes())
            lidar_count[key] += arr.shape[0]
            lidar_idx[key] = idx + 1
            done += 1
            if args.progress and done % args.progress == 0:
                print(f"  … 已处理 {done} 条图像/点云，{time_mod.time() - t0:.0f} s", flush=True)

    for fh in lidar_files.values():
        fh.close()
    for topic, rows in img_times.items():
        with (cam_dirs[topic] / "times.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["idx", "t", "filename"])
            wr.writerows(rows)
    for key, rows in lidar_rows.items():
        with (out / f"lidar_{key}_index.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["idx", "t", "start_point", "num_points"])
            wr.writerows(rows)
    if imu_rows:
        with (out / "imu.csv").open("w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["t", "wx", "wy", "wz", "ax", "ay", "az", "qx", "qy", "qz", "qw"])
            wr.writerows([tuple(f"{v:.9f}" for v in r) for r in imu_rows])

    # 标定与 meta
    calib_out = out / "calib"
    calib_out.mkdir(exist_ok=True)
    for name in ("camera_left.yaml", "camera_right.yaml", "imu_v100.yaml", "leica_prism.yaml",
                 "lidar_horz.yaml", "lidar_vert.yaml"):
        src = bag.parent / name
        if src.is_file():
            copy_small(src, calib_out / name)

    def load(name: str) -> dict:
        p = calib_out / name
        return p.read_text(encoding="utf-8") if p.is_file() else ""

    meta = {
        "dataset": "NTU VIRAL",
        "sequence": bag.stem,
        "source": "https://huggingface.co/datasets/Yuan-Shenghai/NTU-VIRAL-DATASET",
        "converted_from": str(bag),
        "converted_at": time_mod.strftime("%Y-%m-%d %H:%M:%S"),
        "bag_duration_s": round((reader.end_time - reader.start_time) / 1e9, 3),
        "window": {
            "start_offset_s": args.start,
            "duration_s": args.duration,
        },
        "cameras": {
            "image_0": {"topic": TOPIC_LEFT, "count": img_idx.get(TOPIC_LEFT, 0), **parse_camera(load("camera_left.yaml"))}
            if (calib_out / "camera_left.yaml").is_file() else {"topic": TOPIC_LEFT, "count": img_idx.get(TOPIC_LEFT, 0)},
            "image_1": {"topic": TOPIC_RIGHT, "count": img_idx.get(TOPIC_RIGHT, 0), **parse_camera(load("camera_right.yaml"))}
            if (calib_out / "camera_right.yaml").is_file() else {"topic": TOPIC_RIGHT, "count": img_idx.get(TOPIC_RIGHT, 0)},
        },
        "lidar": {
            k: {
                "count": lidar_idx[k],
                "total_points": lidar_count[k],
                "bin": f"lidar_{k}.bin",
                "index": f"lidar_{k}_index.csv",
                "point_format": "float32 x,y,z,intensity 连续存放",
                **parse_lidar(load(f"lidar_{k}.yaml")),
            }
            for k in lidar_keys
        },
        "imu": {
            "topic": TOPIC_IMU,
            "count": len(imu_rows),
            "csv": "imu.csv",
            "columns": "t, wx, wy, wz, ax, ay, az, qx, qy, qz, qw",
            **parse_imu(load("imu_v100.yaml")),
        } if imu_rows else None,
        "ground_truth": {
            "prism": parse_prism(load("leica_prism.yaml")) if (calib_out / "leica_prism.yaml").is_file() else None,
            "note": "Leica 只测棱镜位置，没有姿态真值；官方统计口径是 0.1 s 时间关联。",
        },
        "notes": [
            "时间用消息 header.stamp，单位秒。",
            "图像是原始畸变 mono8 图，尺寸见 cameras.*.image_width/height。",
            "点云在各自激光坐标系下，转机体系用 lidar.*.T_Body_Lidar。",
            "T_Body_Cam / T_Body_Lidar / T_Body_Prism 都是把点从 Body 系变到该传感器系的齐次矩阵。",
            "官方 Fig.1 画的机体坐标轴是 x 前、y 右、z 下（FRD），不是 x 前 y 左 z 上；"
            "所以棱镜的 t_body_prism.z=-0.273 表示棱镜在 IMU 原点上方 0.27 m（机顶桅杆），水平激光 z=+0.055 表示在原点下方 5.5 cm。",
            "IMU 的 linear_acceleration 是机体 FRD 下的比力（a - 重力向量）：静止时实测 (0,0,-9.6) m/s^2，即 -z 指向上，与 z 轴朝下一致。",
            "IMU 的 orientation 是机体系到 NED 的四元数（含 yaw；数据本身没有姿态真值）；要放到 z 朝上的世界系，向量按 ENU=(N,E-U) 换轴。",
            "真值 gt.tum 是 Leica 棱镜位置，本地坐标 z 朝上（高度 0–4.75 m），没有姿态。",
        ],
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成：{out}")
    for topic in sorted(img_times):
        rows = img_times[topic]
        if rows:
            print(f"  {topic}: {len(rows)} 帧，t {rows[0][1]:.3f} – {rows[-1][1]:.3f}")
    for k in lidar_keys:
        rows = lidar_rows[k]
        if rows:
            print(f"  {TOPIC_LIDAR[k]}: {len(rows)} 帧 / {lidar_count[k]} 点，t {rows[0][1]:.3f} – {rows[-1][1]:.3f}")
    if imu_rows:
        print(f"  {TOPIC_IMU}: {len(imu_rows)} 条，t {imu_rows[0][0]:.3f} – {imu_rows[-1][0]:.3f}")
    print(f"  用时 {time_mod.time() - t0:.0f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NTU VIRAL ROS 1 bag → 本项目数据目录")
    ap.add_argument("--bag", required=True, help="eee_03.bag 的路径")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cameras", choices=("both", "left", "right", "none"), default="both")
    ap.add_argument("--lidar", choices=("both", "horz", "vert", "none"), default="horz")
    ap.add_argument("--imu", choices=("vector", "none"), default="vector", help="vector=/imu/imu（VectorNav 385 Hz）")
    ap.add_argument("--image-format", choices=("png", "jpg"), default="png")
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--start", type=float, default=None, help="从序列开头偏移多少秒开始")
    ap.add_argument("--duration", type=float, default=None, help="只取多少秒（默认整条序列）")
    ap.add_argument("--progress", type=int, default=500, help="每处理多少帧打印一次进度，0 = 不打印")
    args = ap.parse_args(argv)
    return convert(args)


if __name__ == "__main__":
    sys.exit(main())
