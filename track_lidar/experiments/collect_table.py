"""把三人的实验表汇成一张总表 `log/experiments.csv`（docs/03 §8：log/ 放只追加汇总表）。

用法（仓库根目录）：

  py -3 -B -m track_lidar.experiments.collect_table
  py -3 -B -m track_lidar.experiments.collect_table --out log/experiments.csv

三张来源表都用平台的 append_experiment 表头，所以只做拼接、不改数字：
  日期,实验名,数据集,种子,ATE_m,RPE_m,地图误差_m,耗时_s,备注
逐行解析用 csv 模块（备注里带逗号且在引号内），不用 split(',')。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from track_lidar import platform_link  # noqa: E402,F401

from slam_platform.log import HEADER as EXPERIMENT_HEADER  # noqa: E402

SOURCES = {
    "A": "track_lidar/experiments.csv",
    "B": "track_visual/experiments.csv",
    "C": "track_vio/experiments.csv",
}


def read_rows(path: Path) -> list[list[str]]:
    """读一张来源表的正文行（跳过表头）；列数不对的行原样保留并计数提示。"""
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or row[0].strip() == EXPERIMENT_HEADER[0]:
                continue
            rows.append([c.strip() for c in row])
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description="汇总三人实验表到 log/experiments.csv")
    p.add_argument("--out", default="log/experiments.csv")
    args = p.parse_args(argv)

    out_rows: list[list[str]] = []
    seen: set[tuple] = set()
    for who, rel in SOURCES.items():
        path = ROOT / rel
        if not path.exists():
            print(f"[collect_table] {who}: 缺 {rel}（跳过）")
            continue
        rows = read_rows(path)
        bad = [r for r in rows if len(r) != len(EXPERIMENT_HEADER)]
        # 同一张表里同键（日期/实验名/数据集/种子）保留最后一行：重跑会追加同名新行
        per_source: dict[tuple, list[str]] = {}
        for r in rows:
            if len(r) != len(EXPERIMENT_HEADER):
                continue
            per_source[(r[0], r[1], r[2], r[3])] = r
        for key, r in per_source.items():
            if key in seen:
                continue
            seen.add(key)
            out_rows.append(r)
        flag = f"（其中 {len(bad)} 行列数与表头不符，已跳过）" if bad else ""
        dropped = len(rows) - len(bad) - len(per_source)
        if dropped > 0:
            flag += f"（同键重跑 {dropped} 行，保留最后一行）"
        print(f"[collect_table] {who}: {len(rows)} 行{flag} → 收入 {len(per_source)} 行")

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(EXPERIMENT_HEADER)
        for r in sorted(out_rows, key=lambda r: (r[2], r[0], r[1])):
            writer.writerow(r)
    print(f"[collect_table] 写出 {len(out_rows)} 行 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
