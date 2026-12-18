"""A 线 EKF-SLAM 主滤波器（docs/03 的 A 线任务）。

状态：x = [px, py, theta, m0x, m0y, m1x, m1y, ...]
- 预测：轮速增量经平台 `propagate_unicycle`；过程噪声由控制噪声经数值雅可比传进状态
  （不另写一份运动学公式，docs/02 §0）。
- 更新：观测模型在 `obs_model.py`；本文件只做块的装配、Joseph 形式与对称化。
  更新后 P = (I-KH)P(I-KH)^T + KRK^T，展开成 O(n^2) 的形式实现，不建 n*n 的 H。
- 地标：`pending_confirm_count` 次观测确认后才入状态（第 1 次只进待确认表），
  杂波因此在关联阶段被判为 `new` 后很快超时丢弃。
- 关键帧：每条关键帧只存"机体系下的量测点"与轮速相对边，回环配准不使用 EKF 地图，
  避免用估计出来的地图去纠正估计出来的轨迹（循环论证）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .associator import JCBBAssociator, Measurement, NNGateAssociator, individual_candidates
from .config import LidarSlamConfig, chi2_quantile
from .obs_model import (CameraPlanarPosition, LidarRangeBearing, is_positive_definite,
                        mahalanobis_d2, numerical_jacobian)
from .platform_link import propagate_unicycle, wrap_angle


def process_model(pose, ds, dth):
    """一步轮速预测：调用平台函数。"""
    return propagate_unicycle(pose, ds, dth)


def process_jacobians(pose, ds, dth, step: float = 1e-6):
    """G = d(pose')/d(pose)，V = d(pose')/d(ds, dth)。两者都用中心差分走平台函数。"""
    pose = np.asarray(pose, dtype=float).reshape(3)
    g = numerical_jacobian(lambda p: process_model(p, ds, dth), pose, step)
    v = numerical_jacobian(lambda u: process_model(pose, u[0], u[1]), np.array([ds, dth], dtype=float), step)
    return g, v


@dataclass
class PendingLandmark:
    """待确认地标：只用于门限和融合，不入状态。"""

    landmark_id: int
    xy: np.ndarray
    cov: np.ndarray
    t_first: float
    t_last: float
    count: int
    sensor_id: str = "lidar_rb"


@dataclass
class Keyframe:
    """关键帧：位姿 + 机体系量测点 + 相对上一关键帧的轮速边。"""

    index: int
    t: float
    pose: np.ndarray
    points: dict = field(default_factory=dict)   # landmark_id -> 机体系 xy
    odom_rel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    odom_steps: int = 0
    corrections: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cov: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # 该时刻机器人 3x3 协方差
    odom_pose: np.ndarray = field(default_factory=lambda: np.zeros(3))  # 同一时刻的纯轮速积分位姿


@dataclass
class UpdateRecord:
    """一次测量的审计记录，供 NIS 统计与关联评分使用。"""

    t: float
    sensor_id: str
    decision: str
    landmark_id: int = -1
    d2: float = float("nan")
    method: str = "nn_gate"
    fallback: bool = False
    promoted: bool = False
    local_point: Optional[np.ndarray] = None


class EkfSlam:
    """EKF-SLAM。传感器组合由事件循环决定，本类不区分数据来源。"""

    def __init__(self, config: Optional[LidarSlamConfig] = None, init_pose=None,
                 lidar_model=None, camera_model=None):
        self.config = config or LidarSlamConfig()
        cfg = self.config
        self.model = lidar_model or LidarRangeBearing(cfg.sigma_range, cfg.sigma_bearing)
        self.camera_model = camera_model or CameraPlanarPosition(cfg.camera_sigma_px, cfg.camera_min_depth_m)
        self.associator = (
            JCBBAssociator(cfg) if cfg.method == "jcbb" else NNGateAssociator(cfg)
        )

        self.x = np.zeros(3, dtype=float)
        if init_pose is not None:
            self.x[:] = np.asarray(init_pose, dtype=float).reshape(3)
            self.x[2] = wrap_angle(self.x[2])
        self.P = np.diag([cfg.init_sigma_xy ** 2, cfg.init_sigma_xy ** 2, cfg.init_sigma_theta ** 2])

        self._ids: list[int] = []
        self._idx: dict[int, int] = {}
        self._next_id = 0

        self.pending: list[PendingLandmark] = []
        self.keyframes: list[Keyframe] = []
        self.records: list[UpdateRecord] = []
        self.stats = {
            "matched": 0, "pending": 0, "promoted": 0, "new": 0, "rejected": 0,
            "fallback": 0, "skipped": 0, "update_skipped": 0, "reconditioned": 0,
        }
        self.nis: list[float] = []

        # 关键帧累计量
        self._kf_points: dict[int, np.ndarray] = {}
        self._acc_rel = np.zeros(3)
        self._acc_steps = 0
        self._last_keyframe_t = -np.inf
        self._last_recond_t = -np.inf
        # 纯轮速积分轨迹（不回环、不更新）：位姿图可以选它当节点初值
        self._odom_pose = np.asarray(self.x[0:3], dtype=float).copy()

    # ------------------------------------------------------------------ 查询
    @property
    def n(self) -> int:
        return int(self.x.shape[0])

    @property
    def pose(self) -> np.ndarray:
        return self.x[0:3]

    @property
    def cov(self) -> np.ndarray:
        return self.P

    def robot_cov(self) -> np.ndarray:
        return self.P[0:3, 0:3]

    def recondition(self, eigen_floor: Optional[float] = None) -> int:
        """把 P 投影回半正定：对称化 + 特征值下界，返回被抬起的特征值个数。

        长时间近乎无噪声的更新会把位姿协方差压到极小的量级，条件数随之爆掉；
        之后 S = H P Hᵀ + R 可能不再是正定矩阵，马氏距离出现负值（实测无噪声
        序列 t≈55.4 s 一帧把位姿踢飞 7.2 m）。这里不改变可观测的物理量，只做
        数值修复，并把次数记进 stats["reconditioned"]。
        """
        floor = self.config.cov_eigen_floor if eigen_floor is None else float(eigen_floor)
        p = 0.5 * (self.P + self.P.T)
        w, v = np.linalg.eigh(p)
        bad = int(np.sum(w < floor))
        if bad:
            w = np.maximum(w, floor)
            p = (v * w) @ v.T
            self.P = 0.5 * (p + p.T)
        self.stats["reconditioned"] = int(self.stats.get("reconditioned", 0)) + bad
        return bad

    def landmark_count(self) -> int:
        return len(self._ids)

    def landmark_ids(self) -> list[int]:
        return list(self._ids)

    def landmark_slice(self, lid: int) -> tuple[int, int]:
        k = self._idx[lid]
        s = 3 + 2 * k
        return s, s + 2

    def landmark(self, lid: int) -> np.ndarray:
        s, e = self.landmark_slice(lid)
        return self.x[s:e]

    def blocks(self, lid: int):
        """返回 (P_vv, P_vm, P_mm)。"""
        s, e = self.landmark_slice(lid)
        return self.P[0:3, 0:3], self.P[0:3, s:e], self.P[s:e, s:e]

    def model_for(self, ctx) -> object:
        """测量上下文可以指定自己的观测模型（E6 的相机伪测量）。"""
        if isinstance(ctx, dict) and ctx.get("model") is not None:
            return ctx["model"]
        return self.model

    def innovation(self, z, lid: int, ctx=None):
        model = self.model_for(ctx)
        return model.validate(z, self.x[0:3], self.landmark(lid), self.blocks(lid), ctx)

    def linearize(self, z, lid: int, ctx=None):
        """关联器缓存用：一次返回 (d2, nu, h_x, h_m, r)，统计量口径与 innovation 一致。"""
        model = self.model_for(ctx)
        return model.linearize(z, self.x[0:3], self.landmark(lid), self.blocks(lid), ctx)

    def landmark_map(self):
        """(ids, xy (M,2), cov (M,2,2))。"""
        self.check_consistent()
        ids = list(self._ids)
        xy = np.array([self.landmark(lid) for lid in ids], dtype=float) if ids else np.zeros((0, 2))
        covs = np.array([self.P[s:e, s:e] for s, e in (self.landmark_slice(lid) for lid in ids)],
                        dtype=float) if ids else np.zeros((0, 2, 2))
        return ids, xy, covs

    def check_consistent(self):
        """状态、协方差与地标索引三者必须始终同长；不一致就是 bug，早点炸出来。"""
        if not (self.x.shape[0] == self.P.shape[0] == 3 + 2 * len(self._ids) == 3 + 2 * len(self._idx)):
            raise AssertionError(
                f"状态不一致: x={self.x.shape}, P={self.P.shape}, "
                f"ids={len(self._ids)}, idx={len(self._idx)}"
            )
        return True

    # ------------------------------------------------------------------ 预测
    def predict(self, ds: float, dth: float) -> np.ndarray:
        cfg = self.config
        g, v = process_jacobians(self.x[0:3], ds, dth)
        q = v @ np.diag([cfg.sigma_trans ** 2, cfg.sigma_rot ** 2]) @ v.T

        self.x[0:3] = process_model(self.x[0:3], ds, dth)

        # P⁻ = G P G^T + Q，G 只有前 3 行不是单位阵：位姿块是 G_v P_vv G_v^T + Q，
        # 位姿-地标交叉块是 G_v P_vm，地标块不变。写成 g @ P[0:3, :] 会漏掉右边的 G_v^T，
        # 使 P 失去对称性、甚至变成非正定（曾导致 t≈6s 位姿跳变）。
        p = self.P.copy()
        pose_blk = g @ self.P[0:3, 0:3] @ g.T + q
        cross = g @ self.P[0:3, 3:]
        p[0:3, 0:3] = pose_blk
        p[0:3, 3:] = cross
        p[3:, 0:3] = cross.T
        self.P = 0.5 * (p + p.T)

        # 关键帧之间的轮速相对边（用同一套运动学累积，不用 EKF 位姿差）
        self._acc_rel = process_model(self._acc_rel, ds, dth)
        self._acc_steps += 1
        # 纯轮速积分轨迹（供位姿图选 odom 基座时用）
        self._odom_pose = process_model(self._odom_pose, ds, dth)
        return self.x[0:3]

    # ------------------------------------------------------------------ 更新
    def update(self, lid: int, z, ctx=None) -> float:
        """标准 EKF 更新（Joseph 形式），返回 NIS = nu^T S^-1 nu。"""
        model = self.model_for(ctx)
        s, e = self.landmark_slice(lid)
        cols = np.array([0, 1, 2, s, s + 1], dtype=int)
        x_v = self.x[0:3].copy()
        lm = self.x[s:e].copy()

        nu = model.residual(z, x_v, lm, ctx)
        h_x, h_m = model.jacobian(x_v, lm, ctx)
        dim_z = int(model.dim_z)
        hc = np.zeros((dim_z, 5), dtype=float)
        hc[:, 0:3] = h_x
        hc[:, 3:5] = h_m

        p_cols = self.P[:, cols]
        s_mat = hc @ self.P[np.ix_(cols, cols)] @ hc.T + model.covariance(ctx)
        if not is_positive_definite(s_mat):
            # 状态协方差数值上退化时先做一次正定投影再重算，仍不行就跳过这次更新
            self.recondition()
            s_mat = hc @ self.P[np.ix_(cols, cols)] @ hc.T + model.covariance(ctx)
        d2 = mahalanobis_d2(nu, s_mat)
        if d2 < 0.0:
            self.stats["update_skipped"] += 1
            return float("nan")
        try:
            pht = p_cols @ hc.T
            k = np.linalg.solve(s_mat.T, pht.T).T
        except np.linalg.LinAlgError:
            self.stats["update_skipped"] += 1
            return float("nan")
        if not np.all(np.isfinite(k)) or not np.isfinite(d2):
            self.stats["update_skipped"] += 1
            return float("nan")

        self.x = self.x + k @ nu
        self.x[2] = wrap_angle(self.x[2])

        hp = hc @ self.P[cols, :]
        khp = k @ hp
        p = self.P - khp - khp.T + k @ s_mat @ k.T
        self.P = 0.5 * (p + p.T)
        self.nis.append(d2)
        return d2

    # ------------------------------------------------------------------ 地标
    def augment(self, lid: int, z, ctx=None) -> None:
        """把一个地标塞进状态，协方差走模型的 `init_inverse` 雅可比。"""
        if lid in self._idx:
            raise ValueError(f"地标 id {lid} 已在状态里")
        model = self.model_for(ctx)
        lm, g_p, g_z = model.init_inverse(z, self.x[0:3], ctx)
        r = model.covariance(ctx)

        n_old = self.n
        new_row = g_p @ self.P[0:3, :]
        p_mm = g_p @ self.P[0:3, 0:3] @ g_p.T + g_z @ r @ g_z.T

        p_new = np.empty((n_old + 2, n_old + 2), dtype=float)
        p_new[:n_old, :n_old] = self.P
        p_new[n_old:, :n_old] = new_row
        p_new[:n_old, n_old:] = new_row.T
        p_new[n_old:, n_old:] = p_mm
        self.P = 0.5 * (p_new + p_new.T)
        self.x = np.concatenate([self.x, np.asarray(lm, dtype=float).reshape(2)])
        self._idx[lid] = len(self._ids)
        self._ids.append(lid)

    def new_id(self) -> int:
        lid = self._next_id
        self._next_id += 1
        return lid

    # ---- 待确认地标 ----
    def pending_world(self, m: Measurement):
        """测量的世界系点与它的协方差（含当前位姿不确定度、观测噪声）。"""
        model = self.model_for(m.ctx)
        lm, g_p, g_z = model.init_inverse(m.z, self.x[0:3], m.ctx)
        r = model.covariance(m.ctx)
        s_meas = g_p @ self.P[0:3, 0:3] @ g_p.T + g_z @ r @ g_z.T
        return np.asarray(lm, dtype=float), s_meas

    def _match_pending(self, m: Measurement, used: set):
        gate = chi2_quantile(2, self.config.pending_confirm_level)
        lm, s_meas = self.pending_world(m)
        best = None
        for p in self.pending:
            if p.landmark_id in used or p.sensor_id != m.sensor_id:
                continue
            total = s_meas + p.cov
            nu = lm - p.xy
            d2 = mahalanobis_d2(nu, total)
            if 0.0 <= d2 <= gate and (best is None or d2 < best[1]):
                best = (p, d2, nu, s_meas)
        return best

    def _fuse_pending(self, p: PendingLandmark, m: Measurement, s_meas, nu, t: float) -> None:
        k = p.cov @ np.linalg.inv(p.cov + s_meas)
        p.xy = p.xy + k @ nu
        p.cov = (np.eye(2) - k) @ p.cov @ (np.eye(2) - k).T + k @ s_meas @ k.T
        p.cov = 0.5 * (p.cov + p.cov.T)
        p.count += 1
        p.t_last = t

    def _new_pending(self, m: Measurement, t: float) -> Optional[PendingLandmark]:
        if len(self.pending) >= self.config.pending_max:
            self.pending.pop(0)
        try:
            lm, s_meas = self.pending_world(m)
        except (ValueError, np.linalg.LinAlgError):
            self.stats["skipped"] += 1
            return None
        p = PendingLandmark(
            landmark_id=self.new_id(), xy=lm, cov=s_meas,
            t_first=t, t_last=t, count=1, sensor_id=m.sensor_id,
        )
        self.pending.append(p)
        return p

    def drop_stale_pending(self, t: float) -> int:
        n0 = len(self.pending)
        self.pending = [p for p in self.pending
                        if t - p.t_last <= self.config.pending_timeout_s]
        return n0 - len(self.pending)

    # ------------------------------------------------------------------ 一帧
    def process_scan(self, measurements, t: float) -> list[UpdateRecord]:
        """处理同一时刻的一组测量：关联 → 更新 / 待确认 / 新建。"""
        records: list[UpdateRecord] = []
        measurements = list(measurements)
        if not measurements:
            return records
        self.drop_stale_pending(t)
        if t - self._last_recond_t >= self.config.recondition_period_s:
            self.recondition()
            self._last_recond_t = t
        results = self.associator.associate_scan(self, measurements)
        used_pending: set = set()

        for m, res in zip(measurements, results):
            model = self.model_for(m.ctx)
            x_v_prior = self.x[0:3].copy()
            rec = UpdateRecord(
                t=t, sensor_id=m.sensor_id, decision=res.decision,
                landmark_id=res.landmark_id if res.decision == "matched" else -1,
                d2=res.d2, method=res.method, fallback=res.fallback,
            )
            if res.fallback:
                self.stats["fallback"] += 1

            if res.decision == "matched":
                d2 = self.update(res.landmark_id, m.z, m.ctx)
                rec.d2 = d2
                rec.local_point = model.local_point(m.z, x_v_prior, m.ctx)
                self._kf_points[res.landmark_id] = rec.local_point
                self.stats["matched"] += 1
            else:
                hit = self._match_pending(m, used_pending) if res.decision == "new" else None
                if hit is not None:
                    p, d2, nu, s_meas = hit
                    used_pending.add(p.landmark_id)
                    self._fuse_pending(p, m, s_meas, nu, t)
                    rec.decision = "pending"
                    rec.landmark_id = p.landmark_id
                    rec.d2 = d2
                    self.stats["pending"] += 1
                    if p.count >= self.config.pending_confirm_count:
                        self.augment(p.landmark_id, m.z, m.ctx)
                        self.pending.remove(p)
                        rec.promoted = True
                        rec.local_point = model.local_point(m.z, x_v_prior, m.ctx)
                        self._kf_points[p.landmark_id] = rec.local_point
                        self.stats["promoted"] += 1
                elif res.decision == "new":
                    p = self._new_pending(m, t)
                    rec.landmark_id = p.landmark_id if p is not None else -1
                    self.stats["new"] += 1
                else:
                    rec.landmark_id = -1
                    self.stats["rejected"] += 1
            records.append(rec)

        self.records.extend(records)
        return records

    # ------------------------------------------------------------------ 关键帧
    def maybe_keyframe(self, t: float, force: bool = False) -> Optional[Keyframe]:
        if not force:
            if t - self._last_keyframe_t < self.config.keyframe_period_s:
                return None
            if len(self._kf_points) < self.config.loop_min_shared:
                return None
        if not self._kf_points and not force:
            return None
        kf = Keyframe(
            index=len(self.keyframes), t=t, pose=self.x[0:3].copy(),
            points=dict(self._kf_points), odom_rel=self._acc_rel.copy(),
            odom_steps=self._acc_steps, cov=self.robot_cov().copy(),
            odom_pose=self._odom_pose.copy(),
        )
        self.keyframes.append(kf)
        self._kf_points = {}
        self._acc_rel = np.zeros(3)
        self._acc_steps = 0
        self._last_keyframe_t = t
        return kf

    # ------------------------------------------------------------------ 审计
    def nis_stats(self, skip_first: int = 0):
        vals = np.asarray(self.nis[skip_first:], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return {"n": 0, "mean": float("nan"), "median": float("nan"),
                    "in_99": float("nan"), "in_95": float("nan")}
        gate95 = chi2_quantile(2, 0.95)
        gate99 = chi2_quantile(2, 0.99)
        return {
            "n": int(vals.size),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "in_95": float(np.mean(vals <= gate95)),
            "in_99": float(np.mean(vals <= gate99)),
        }

    def summary(self) -> dict:
        return {
            "landmarks": self.landmark_count(),
            "pending": len(self.pending),
            "keyframes": len(self.keyframes),
            "stats": dict(self.stats),
        }
