"""复跑共享序列 E4、E5 以及多种子验证。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from shutil import copyfile

import numpy as np

from .experiments import CACHE, PROJECT, REPORT, RESULTS, ROOT
from .experiments.e4_compare import run_e4
from .experiments.e5_sensitivity import run_e5
from .experiments.repeat_seeds import SEEDS, repeat_one, summarize, write_rows
from .experiments.validate_dense import additional_loops, validate


def shared_sequence(log):
    data = PROJECT / "data" / "loop_seed0"
    for name, run in (("e4", run_e4), ("e5", run_e5)):
        out = CACHE / name
        rows = run(data, out, log=log, report_dir=REPORT)
        copyfile(out / "summary.csv", RESULTS / f"{name}.csv")
        print(f"{name.upper()} 完成，共 {len(rows)} 组", flush=True)
    primary = CACHE / "e4" / "tight_vio_known_bias.tum"
    if primary.read_bytes() != (CACHE / "e5" / "frequency_100hz.tum").read_bytes():
        raise ValueError("E4 主线与 E5 原始 100 Hz 轨迹不一致")
    copyfile(primary, ROOT / "est.tum")


def aggregate(group, rows):
    stats = summarize(rows)
    for stat in stats:
        stat["group"] = group
        for key in ("key_rpe", "mid_rpe"):
            values = [r[key] for r in rows if r["name"] == stat["name"] and key in r]
            stat[key] = np.mean(values) if values else ""
    return stats


def repeats(jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        e4 = list(pool.map(validate, SEEDS))
        e5 = list(pool.map(repeat_one, SEEDS))
        extra = [r for group in pool.map(additional_loops, range(10, 20)) for r in group]

    local = [r for group, _ in e4 for r in group]
    sensitivity = [r for group, _ in e5 for r in group]
    checks = []
    for (_, visual), (_, bias) in zip(e4, e5, strict=True):
        if visual["seed"] != bias["seed"]:
            raise ValueError("E4、E5 的噪声种子不一致")
        checks.append({**visual, **bias})
    write_rows(RESULTS / "checks.csv", checks)
    edges = {(r["seed"], "loop_on"): r["fixed_edges"] for r in checks}
    edges.update({(r["seed"], "loop_redetect"): r["redetected_edges"] for r in checks})
    for row in local:
        row["edges"] = edges.get((row["seed"], row["name"]), 0 if row["name"] == "ba_on" else "")
    write_rows(RESULTS / "e4_runs.csv", local + extra)
    write_rows(RESULTS / "e5_runs.csv", sensitivity)
    write_rows(RESULTS / "summary.csv", aggregate("E4", local) +
               aggregate("E4_extra", extra) + aggregate("E5", sensitivity))
    from .experiments.plot_repeats import main as plot
    plot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("seed0", "repeats", "all"), default="seed0")
    parser.add_argument("--jobs", type=int, default=4, help="多种子验证并行进程数")
    parser.add_argument("--no-log", action="store_true", help="不向 experiments.csv 追加记录")
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if args.suite in ("seed0", "all"):
        shared_sequence(None if args.no_log else ROOT / "experiments.csv")
    if args.suite in ("repeats", "all"):
        repeats(args.jobs)


if __name__ == "__main__":
    main()
