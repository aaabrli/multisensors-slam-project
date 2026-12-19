"""把 NTU VIRAL 的官方真值 CSV 转成全组共用的 gt.tum。

官方 CSV（ground_truth/eee_03/ground_truth.csv）列：
    %time, field.header.seq, field.header.stamp,
    field.pose.position.x/y/z, field.pose.orientation.x/y/z/w

- `%time` 是 CSV 记录时间，`field.header.stamp` 是消息自带时间，两者都是纳秒。
  默认用消息自带时间（`field`），可用 `--time-source record` 改用记录时间。
- 四元数列在 eee_03 上恒为 (0,0,0,1)：Leica 只测棱镜位置，没有姿态真值。
  转换时照抄这四列，只为填满 TUM 的八列，**不要**把它当作姿态真值使用。

用法（项目根目录）：
    py -3 scripts/ntuviral_gt_to_tum.py
    py -3 scripts/ntuviral_gt_to_tum.py --csv <path> --out <path>
    py -3 scripts/ntuviral_gt_to_tum.py --selftest

默认输入 data/ntu_viral/eee_03/ground_truth.csv，输出 data/ntu_viral/eee_03/gt.tum。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "ntu_viral" / "eee_03" / "ground_truth.csv"
DEFAULT_OUT = ROOT / "data" / "ntu_viral" / "eee_03" / "gt.tum"

COL_TIME_RECORD = "%time"
COL_TIME_FIELD = "field.header.stamp"
COLS_POS = [f"field.pose.position.{a}" for a in ("x", "y", "z")]
COLS_QUAT = [f"field.pose.orientation.{a}" for a in ("x", "y", "z", "w")]


def read_gt_csv(path: Path, time_source: str = "field") -> list[tuple[float, float, float, float, float, float, float, float]]:
    """读官方 CSV，返回 [(t, tx, ty, tz, qx, qy, qz, qw)]，t 单位秒。"""
    if not path.is_file():
        raise FileNotFoundError(f"找不到真值 CSV：{path}")
    time_col = COL_TIME_FIELD if time_source == "field" else COL_TIME_RECORD
    rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        for name in [time_col, *COLS_POS, *COLS_QUAT]:
            if name not in header:
                raise ValueError(f"CSV 缺少列 {name!r}；实际表头：{header}")
        prev_t = -math.inf
        for row in reader:
            raw = row.get(time_col)
            if raw is None or raw == "":
                continue
            t = float(raw) * 1e-9
            if t < prev_t:
                raise ValueError(f"时间倒退：{t} < {prev_t}")
            prev_t = t
            values = [float(row[c]) for c in (*COLS_POS, *COLS_QUAT)]
            rows.append((t, *values))
    if not rows:
        raise ValueError(f"{path} 里没有数据行")
    return rows


def write_tum(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for t, tx, ty, tz, qx, qy, qz, qw in rows:
            fh.write(f"{t:.9f} {tx:.9f} {ty:.9f} {tz:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")


def summarize(rows) -> str:
    ts = [r[0] for r in rows]
    span = ts[-1] - ts[0]
    step = [b - a for a, b in zip(ts, ts[1:])]
    path_len = 0.0
    for a, b in zip(rows, rows[1:]):
        path_len += math.dist(a[1:4], b[1:4])
    pos = [r[1:4] for r in rows]
    mins = [min(p[i] for p in pos) for i in range(3)]
    maxs = [max(p[i] for p in pos) for i in range(3)]
    orient_identity = all(abs(r[4]) < 1e-12 and abs(r[5]) < 1e-12 and abs(r[6]) < 1e-12 and abs(r[7] - 1.0) < 1e-12 for r in rows)
    med = sorted(step)[len(step) // 2] if step else float("nan")
    lines = [
        f"行数            : {len(rows)}",
        f"时间范围        : {ts[0]:.3f} – {ts[-1]:.3f}（{span:.1f} s）",
        f"采样间隔中位数  : {med * 1000:.2f} ms",
        f"轨迹长度        : {path_len:.2f} m",
        f"位置范围 (x/y/z) : [{mins[0]:.2f}, {maxs[0]:.2f}] / [{mins[1]:.2f}, {maxs[1]:.2f}] / [{mins[2]:.2f}, {maxs[2]:.2f}]",
        f"四元数是否全为单位: {'是（无姿态真值）' if orient_identity else '否'}",
    ]
    return "\n".join(lines)


def selftest() -> int:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_path = tmp_path / "gt.csv"
        csv_path.write_text(
            "%time,field.header.seq,field.header.stamp,"
            "field.pose.position.x,field.pose.position.y,field.pose.position.z,"
            "field.pose.orientation.x,field.pose.orientation.y,field.pose.orientation.z,field.pose.orientation.w\n"
            "1609060363469641381,1,1609060363469351911,0.5,-1.25,0.125,0.0,0.0,0.0,1.0\n"
            "1609060363568476157,2,1609060363568032884,0.75,-1.0,0.25,0.0,0.0,0.0,1.0\n",
            encoding="utf-8",
        )
        rows = read_gt_csv(csv_path)
        assert len(rows) == 2, rows
        assert abs(rows[0][0] - 1609060363.469351911) < 1e-6, rows[0][0]
        assert rows[0][1:4] == (0.5, -1.25, 0.125), rows[0]
        assert rows[1][4:8] == (0.0, 0.0, 0.0, 1.0), rows[1]
        out = tmp_path / "gt.tum"
        write_tum(rows, out)
        text = out.read_text(encoding="utf-8").strip().splitlines()
        assert len(text) == 2 and len(text[0].split()) == 8, text
        assert abs(float(text[0].split()[0]) - 1609060363.469351911) < 1e-6, text[0]
        rows_rec = read_gt_csv(csv_path, time_source="record")
        assert abs(rows_rec[0][0] - 1609060363.469641381) < 1e-6, rows_rec[0][0]
        print("[PASS] selftest：字段解析、纳秒换算、TUM 八列、两种时间源")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NTU VIRAL 真值 CSV → 共用 gt.tum")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--time-source", choices=("field", "record"), default="field")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    rows = read_gt_csv(args.csv, time_source=args.time_source)
    write_tum(rows, args.out)
    print(f"输入 : {args.csv}（时间源 {args.time_source}）")
    print(f"输出 : {args.out}")
    print(summarize(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
