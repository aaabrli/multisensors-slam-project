"""A 线主程序：轮速 + 2D 激光的 EKF-SLAM（可选 JCBB、可选位姿图回环）。

仓库根目录下的用法：
  py -3 -m track_lidar.run_slam                                  # 主线：EKF + JCBB + 回环
  py -3 -m track_lidar.run_slam --mode ekf --method nn           # 消融：单门限最近邻
  py -3 -m track_lidar.run_slam --mode odom --out track_lidar/est_odom.tum
  py -3 -m track_lidar.run_slam --sensors wheel_odom,lidar_rb,cam_px --name a-ekf-jcbb-cam
  py -3 -m track_lidar.run_slam --csv track_lidar/experiments.csv --name a-ekf-jcbb

输出 est.tum、一行 JSON 摘要；--csv 时追加一行到实验表；--dump 时把逐事件轨迹与
协方差存 npz（给 E2/E3 的事后分析用）。估计器本身不读 associations.npz：
映射到真值 id、算地图误差与关联评分都发生在跑完之后（track_lidar/audit.py）。
"""
from __future__ import annotations

import argparse
import json
import time as _time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import pose_graph as pg
from .associator import Measurement
from .audit import map_error_matched, match_ids_to_gt, remap_ids
from .config import LidarSlamConfig
from .ekf_slam import EkfSlam
from .platform_link import (CAMERA, append_experiment, evaluate_poses, load_associations,
                            load_sequence, propagate_unicycle, score_associations,
                            write_tum)

ALL_SENSORS = ("wheel_odom", "lidar_rb", "cam_px", "imu")


@dataclass
class RunResult:
    times: np.ndarray
    poses: np.ndarray
    robot_covs: np.ndarray
    ids: np.ndarray
    events: list
    gt_times: np.ndarray
    gt_poses: np.ndarray
    gt_map: np.ndarray
    mode: str
    method: str
    sensors: tuple
    estimator: object = None
    stats: dict = field(default_factory=dict)
    pose_graph: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def times_poses(self):
        return self.times, self.poses


def load_data(data_dir, seed: int = 0, sensors=None, noise: bool = True):
    """优先读磁盘序列；目录不存在时用平台按种子生成（不写盘）。"""
    path = Path(data_dir)
    if path.exists() and (path / "sequence.npz").exists():
        return load_sequence(path)
    from .platform_link import generate_sequence

    return generate_sequence(seed=seed, sensors=tuple(sensors or ALL_SENSORS), noise=noise)


def _wheel_scan(events, i, j, use_wheel):
    out = []
    for k in range(i, j):
        if events[k][1] == "wheel_odom":
            out.append(k)
    return out if use_wheel else []


def run_sequence(seq, mode: str = "graph", method: str = "jcbb",
                 sensors=("wheel_odom", "lidar_rb"), config=None,
                 verbose: bool = False, graph_base: str = "ekf") -> RunResult:
    """按事件时间序跑一条序列。mode: odom（只积分轮速）/ ekf / graph（+位姿图回环）。"""
    cfg = (config or LidarSlamConfig()).override(method=method)
    events = list(seq.events)
    n = len(events)
    use_wheel = "wheel_odom" in sensors
    use_lidar = "lidar_rb" in sensors
    use_cam = "cam_px" in sensors
    if not (use_wheel or use_lidar or use_cam):
        raise ValueError("至少要开一个传感器")

    init_pose = np.asarray(seq.gt_poses[0], dtype=float).reshape(3).copy()
    landmark_z = float(seq.meta.get("landmark_z_m", 1.2))

    ekf = None if mode == "odom" else EkfSlam(config=cfg, init_pose=init_pose)
    cam_model = None
    if use_cam and ekf is not None:
        cam_model = ekf.camera_model

    odom = init_pose.copy()
    times, poses, covs = [], [], []
    odom_poses = []
    ids = np.full(n, -1, dtype=int)
    t0 = _time.perf_counter()

    i = 0
    while i < n:
        t = float(events[i][0])
        j = i
        while j < n and float(events[j][0]) == t:
            j += 1

        # 1) 轮速：同一时刻只有一条，先积分再更新
        for k in range(i, j):
            if events[k][1] != "wheel_odom":
                continue
            ds, dth = float(events[k][2][0]), float(events[k][2][1])
            odom = propagate_unicycle(odom, ds, dth)
            if ekf is not None and use_wheel:
                ekf.predict(ds, dth)

        # 2) 激光：同一时刻的事件算一帧
        lidx = [k for k in range(i, j) if events[k][1] == "lidar_rb"]
        if lidx and ekf is not None and use_lidar:
            scan = [Measurement(z=np.asarray(events[k][2], dtype=float)[:2],
                                sensor_id="lidar_rb", time=t, index=k) for k in lidx]
            recs = ekf.process_scan(scan, t)
            for k, rec in zip(lidx, recs):
                if rec.landmark_id is not None and int(rec.landmark_id) >= 0:
                    ids[k] = int(rec.landmark_id)

        # 3) 相机：像素反投到已知高度平面，当作世界系 xy 的伪测量（E6）
        cidx = [k for k in range(i, j) if events[k][1] == "cam_px"]
        if cidx and ekf is not None and use_cam:
            scan = []
            for k in cidx:
                u, v = float(events[k][2][0]), float(events[k][2][1])
                xy = cam_model.measurement(ekf.pose, u, v, camera=CAMERA,
                                           landmark_z=landmark_z)
                if xy is None:
                    ekf.stats["skipped"] += 1
                    continue
                ctx = {"model": cam_model, "pose": ekf.pose.copy(),
                       "u": u, "v": v, "camera": CAMERA, "landmark_z": landmark_z}
                scan.append(Measurement(z=np.asarray(xy, dtype=float), ctx=ctx,
                                        sensor_id="cam_px", time=t, index=k))
            if scan:
                recs = ekf.process_scan(scan, t)
                for m, rec in zip(scan, recs):
                    if rec.landmark_id is not None and int(rec.landmark_id) >= 0:
                        ids[m.index] = int(rec.landmark_id)

        # 只在“状态真的被这一步改过”的时刻记一行：A 线没有 IMU，轮速 10 Hz 与激光
        # 5 Hz 之外的事件（IMU 100 Hz）不改变状态。若按每个事件时间都记一行，轨迹
        # 会是一条保持上一拍位姿的阶梯，与 100 Hz 连续真值比出来的是采样滞后
        # （实测在无噪声序列上 ATE 0.0534 m，而按轮速节拍比只有 3.3e-13 m）。
        active = False
        for k in range(i, j):
            sensor_id = events[k][1]
            if sensor_id == "wheel_odom" and use_wheel:
                active = True
            elif sensor_id == "lidar_rb" and ekf is not None and use_lidar:
                active = True
            elif sensor_id == "cam_px" and ekf is not None and use_cam:
                active = True
        if not active:
            i = j
            continue
        times.append(t)
        odom_poses.append(odom.copy())
        if ekf is None:
            poses.append(odom.copy())
            covs.append(np.zeros((3, 3), dtype=float))
        else:
            poses.append(ekf.pose.copy())
            covs.append(ekf.robot_cov().copy())
            ekf.maybe_keyframe(t)
        i = j

    if ekf is not None:
        ekf.maybe_keyframe(float(events[-1][0]), force=True)

    graph_info = {}
    out_poses = np.asarray(poses, dtype=float)
    if mode == "graph" and ekf is not None and len(ekf.keyframes) >= 3:
        graph_info = refine_with_pose_graph(ekf, cfg, base=graph_base, verbose=verbose)
        if graph_info.get("delta") is not None:
            kf_times = np.array([kf.t for kf in ekf.keyframes], dtype=float)
            base_poses = (np.asarray(odom_poses, dtype=float)
                          if graph_info.get("base") == "odom" else out_poses)
            out_poses = pg.apply_corrections(np.asarray(times, dtype=float),
                                             base_poses, kf_times, graph_info["delta"])

    elapsed = _time.perf_counter() - t0
    stats = dict(ekf.stats) if ekf is not None else {}
    if ekf is not None:
        stats["landmarks"] = ekf.landmark_count()
        stats["pending"] = len(ekf.pending)
        stats["keyframes"] = len(ekf.keyframes)
        stats["nis"] = ekf.nis_stats()
    return RunResult(
        times=np.asarray(times, dtype=float), poses=out_poses,
        robot_covs=np.asarray(covs, dtype=float), ids=ids, events=events,
        gt_times=np.asarray(seq.gt_times, dtype=float),
        gt_poses=np.asarray(seq.gt_poses, dtype=float),
        gt_map=np.asarray(seq.gt_map, dtype=float),
        mode=mode, method=method, sensors=tuple(sensors), estimator=ekf,
        stats=stats, pose_graph=graph_info, elapsed_s=elapsed,
    )


def refine_with_pose_graph(ekf: EkfSlam, cfg: LidarSlamConfig, base: str = "ekf",
                           verbose: bool = False) -> dict:
    """关键帧位姿图 + 共享地标配准出的回环边，LM 优化。

    base="ekf"：节点初值是 EKF 关键帧位姿，并把它的协方差当节点先验（inv(Σ) 作为
    信息矩阵，对角加 `cfg.loop_prior_floor` 做数值下界）。没有回环边时解停在 EKF
    轨迹上，所以 E1 第二、三列可比；若像早先那样只放里程计边而不给先验，优化器会
    把节点拉回纯里程计解（实测 ATE 从 0.054 m 退化到 0.766 m）。
    base="odom"：节点初值是同一时刻的纯轮速积分位姿，加相邻关键帧的轮速边、不加
    先验。此时轮速边与初值本来就一致，优化器的改动只来自回环边，用来回答「从纯
    里程计出发能靠回环修正到什么程度」。
    """
    kfs = ekf.keyframes
    n_odom = 0
    priors: list = []
    if base == "odom":
        graph = pg.PoseGraph([kf.odom_pose.copy() for kf in kfs])
        for i in range(1, len(kfs)):
            dz, info, steps = pg.odometry_edge(kfs[i - 1], kfs[i],
                                               cfg.sigma_trans, cfg.sigma_rot)
            graph.add_edge(i - 1, i, dz, info, kind="odom", n_shared=int(steps))
        n_odom = len(kfs) - 1
    else:
        for kf in kfs:
            cov = np.asarray(kf.cov, dtype=float).reshape(3, 3)
            cov = 0.5 * (cov + cov.T) + np.eye(3) * cfg.loop_prior_floor
            priors.append(np.linalg.inv(cov))
        graph = pg.PoseGraph([kf.pose.copy() for kf in kfs], node_priors=priors)
    loops = pg.detect_loops(kfs, cfg.loop_min_gap_s, cfg.loop_min_shared,
                            cfg.loop_max_rms, cfg.loop_max_edges,
                            sigma_p=cfg.sigma_range * cfg.loop_sigma_scale,
                            min_spread=cfg.loop_min_spread,
                            per_kf_max=cfg.loop_per_kf_max)
    for e in loops:
        graph.add_edge(**e)
    delta, history = graph.optimize(cfg.pose_graph_iters, cfg.pose_graph_damping,
                                    verbose=verbose)
    pruned = 0
    for _ in range(int(cfg.loop_prune_rounds)):
        removed = graph.prune_edges(delta, cfg.loop_prune_gate)
        if removed <= 0:
            break
        pruned += removed
        delta, history = graph.optimize(cfg.pose_graph_iters, cfg.pose_graph_damping,
                                        verbose=verbose)
    return {
        "delta": delta, "history": history, "loops": len(loops), "base": base,
        "loops_kept": len(graph.edges) - n_odom, "loops_pruned": pruned,
        "chi2_initial": history[0] if history else float("nan"),
        "chi2_final": history[-1] if history else float("nan"),
        "odom_edges": n_odom, "priors": len(priors),
        "prior_chi2": graph.prior_chi2(delta),
    }


def evaluate_result(res: RunResult, data_dir=None, max_match_dist: float = 1.0) -> dict:
    """跑完之后的评估侧工作：ATE/RPE（平台 evaluate_poses）、地图误差、关联评分。"""
    ate, rpe, _ = evaluate_poses(res.times, res.poses, res.gt_times, res.gt_poses,
                                 est_map=None, gt_map=None, delta=1.0)
    out = {"ate": float(ate), "rpe": float(rpe), "map_error": float("nan"),
           "matched_landmarks": 0, "precision": float("nan"), "recall": float("nan")}

    if res.estimator is not None:
        est_ids, est_xy, _covs = res.estimator.landmark_map()
        mapping = match_ids_to_gt(est_ids, est_xy, res.gt_map, max_match_dist)
        rmse, n_match = map_error_matched(est_ids, est_xy, res.gt_map, max_match_dist)
        out["map_error"] = float(rmse)
        out["matched_landmarks"] = int(n_match)
        out["landmark_ids"] = est_ids
        out["landmark_xy"] = est_xy

        if data_dir is not None:
            path = Path(data_dir)
            if path.exists() and (path / "associations.npz").exists():
                remapped = remap_ids(res.ids, mapping)
                precision, recall = score_associations(remapped, path)
                out["precision"] = float(precision)
                out["recall"] = float(recall)
    return out


def note_for(res: RunResult, ev: dict, cfg: LidarSlamConfig) -> str:
    stats = res.stats or {}
    parts = [
        f"mode={res.mode}", f"method={res.method}",
        f"sensors={'+'.join(s.replace('wheel_odom', 'wheel').replace('lidar_rb', 'lidar') for s in res.sensors)}",
        f"landmarks={int(stats.get('landmarks', 0))}",
        f"match={int(ev.get('matched_landmarks', 0))}",
        f"promoted={int(stats.get('promoted', 0))}",
    ]
    if res.pose_graph:
        parts.append(f"pg_base={res.pose_graph.get('base', 'ekf')}")
        parts.append(f"loops={int(res.pose_graph.get('loops', 0))}")
        parts.append(f"pg_loops_kept={int(res.pose_graph.get('loops_kept', 0))}")
        parts.append(f"pg_chi2={res.pose_graph.get('chi2_initial', float('nan')):.1f}"
                     f"->{res.pose_graph.get('chi2_final', float('nan')):.1f}")
    parts.append(f"init_sigma_xy={cfg.init_sigma_xy}")
    return "; ".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description="A 线：轮速 + 2D 激光 EKF-SLAM")
    p.add_argument("--data", default="data/loop_seed0", help="序列目录")
    p.add_argument("--out", default="track_lidar/est.tum", help="输出 TUM 轨迹")
    p.add_argument("--mode", default="graph", choices=("odom", "ekf", "graph"))
    p.add_argument("--graph-base", default="ekf", choices=("ekf", "odom"),
                   help="位姿图节点初值：ekf=关键帧 EKF 位姿（+协方差先验）；odom=纯轮速积分")
    p.add_argument("--method", default="jcbb", choices=("nn", "jcbb"))
    p.add_argument("--sensors", default="wheel_odom,lidar_rb",
                   help="逗号分割，取自 wheel_odom,lidar_rb,cam_px,imu")
    p.add_argument("--csv", default=None, help="实验表路径（追加一行）")
    p.add_argument("--name", default="a-ekf-jcbb")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dump", default=None, help="把逐事件结果存 npz")
    p.add_argument("--summary", default=None, help="把 JSON 摘要写到文件（utf-8）")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    sensors = tuple(s.strip() for s in args.sensors.split(",") if s.strip())
    cfg = LidarSlamConfig().override(method=args.method)
    if not args.quiet:
        print(f"[run_slam] mode={args.mode} method={args.method} sensors={sensors} data={args.data}")
    seq = load_data(args.data, seed=args.seed, sensors=("wheel_odom", "lidar_rb", "cam_px", "imu"))
    res = run_sequence(seq, mode=args.mode, method=args.method, sensors=sensors,
                       config=cfg, verbose=args.verbose, graph_base=args.graph_base)
    ev = evaluate_result(res, data_dir=args.data)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_tum(out_path, res.times, res.poses)

    if args.dump:
        dump = Path(args.dump)
        dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dump, times=res.times, poses=res.poses, covs=res.robot_covs,
            ids=res.ids, gt_times=res.gt_times, gt_poses=res.gt_poses,
            gt_map=res.gt_map, mode=res.mode, method=res.method,
            sensors=np.asarray(res.sensors, dtype=object),
            lm_ids=np.asarray(ev.get("landmark_ids", []), dtype=int),
            lm_xy=np.asarray(ev.get("landmark_xy", np.zeros((0, 2))), dtype=float),
        )

    if args.csv:
        append_experiment(args.csv, name=args.name, seed=args.seed,
                          ate=ev["ate"], rpe=ev["rpe"], elapsed_s=res.elapsed_s,
                          map_error=ev["map_error"], dataset=Path(args.data).name,
                          note=note_for(res, ev, cfg))

    summary = {
        "mode": res.mode, "method": res.method, "sensors": list(res.sensors),
        "ate": ev["ate"], "rpe": ev["rpe"], "map_error": ev["map_error"],
        "matched_landmarks": ev["matched_landmarks"],
        "precision": ev["precision"], "recall": ev["recall"],
        "elapsed_s": res.elapsed_s, "out": str(out_path),
        "stats": {k: (v if not isinstance(v, dict) else v) for k, v in (res.stats or {}).items()},
        "pose_graph": {k: v for k, v in (res.pose_graph or {}).items() if k != "delta"},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.summary:
        sp = Path(args.summary)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
