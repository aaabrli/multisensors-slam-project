"""数据关联：单门限最近邻（nn_gate）与联合兼容 JCBB（docs/02 §5）。

- 关联器只做查询，不改状态；决策由主滤波器执行。
- 门限水平来自 config，不写死。
- JCBB 有节点上限，超限时降级为 nn_gate，并在返回值里标记 `fallback=True`
  （禁止静默降级）。
- 输入统一为 `Measurement`（z + 该测量的上下文），因此同一套关联逻辑同时服务
  激光与相机伪测量。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .config import LidarSlamConfig, chi2_quantile
from .obs_model import mahalanobis_d2


@dataclass
class Measurement:
    """一条待关联的测量。ctx 给观测模型用（相机需要位姿与像素坐标）。"""

    z: np.ndarray
    ctx: Optional[dict] = None
    sensor_id: str = "lidar_rb"
    time: float = 0.0
    index: int = -1


@dataclass
class AssociationResult:
    """一条测量的关联决策。"""

    decision: str  # 'matched' | 'new' | 'rejected'
    landmark_id: Optional[int]
    d2: float
    candidates: list = field(default_factory=list)  # [(lid, d2), ...] 按 d2 升序
    method: str = "nn_gate"
    fallback: bool = False
    joint_d2: float = float("nan")
    n_pairs: int = 0


def individual_candidates(estimator, m: Measurement, gate_d2: float):
    """对状态里每个地标算马氏距离平方，返回 [(lid, d2)]（升序）与 (lid → (d2, nu, S)) 缓存。

    门限是双边区间 [0, gate_d2]：负的 d2 说明 S 非正定（量纲/正定保护见
    `obs_model.mahalanobis_d2`），这种测量一律当无效，不能因为「小于上界」而匹配。
    """
    out = []
    cache = {}
    for lid in estimator.landmark_ids():
        d2, nu, s = estimator.innovation(m.z, lid, m.ctx)
        cache[lid] = (d2, nu, s)
        if np.isfinite(d2) and 0.0 <= d2 <= gate_d2:
            out.append((lid, float(d2)))
    out.sort(key=lambda item: item[1])
    return out, cache


class NNGateAssociator:
    """单门限最近邻：逐条测量取最小 d2，扫描内做一对一贪心分配。"""

    name = "nn_gate"

    def __init__(self, config: LidarSlamConfig):
        self.config = config
        self.gate_d2 = chi2_quantile(2, config.gate_level)

    def associate_scan(self, estimator, scan) -> list[AssociationResult]:
        scan = list(scan)
        results = [
            AssociationResult("new", None, float("nan"), [], self.name) for _ in scan
        ]
        pairs = []
        for i, m in enumerate(scan):
            cand, _cache = individual_candidates(estimator, m, self.gate_d2)
            results[i].candidates = cand
            if cand:
                results[i].d2 = cand[0][1]
            for lid, d2 in cand:
                pairs.append((d2, i, lid))
        pairs.sort(key=lambda item: item[0])
        used_obs, used_lid = set(), set()
        for d2, i, lid in pairs:
            if i in used_obs or lid in used_lid:
                continue
            used_obs.add(i)
            used_lid.add(lid)
            results[i].decision = "matched"
            results[i].landmark_id = lid
            results[i].d2 = float(d2)
            results[i].joint_d2 = float(d2)
            results[i].n_pairs = 1
        for i, res in enumerate(results):
            if res.decision == "matched":
                continue
            # 门限内有候选却没抢到 → 冲突，判不可信，不新建地标
            res.decision = "rejected" if res.candidates else "new"
        return results


class JCBBAssociator:
    """联合兼容 JCBB（Neira & Tardós）。先最大化配对数，再最小化联合马氏距离。"""

    name = "jcbb"

    def __init__(self, config: LidarSlamConfig):
        self.config = config
        self.gate_d2 = chi2_quantile(2, config.gate_level)
        self.fallback = NNGateAssociator(config)

    def associate_scan(self, estimator, scan) -> list[AssociationResult]:
        scan = list(scan)
        if not scan or not estimator.landmark_count():
            return self.fallback.associate_scan(estimator, scan)

        cache = self._linearize_scan(estimator, scan)
        cand = [
            sorted(
                [
                    (lid, info[0])
                    for lid, info in per.items()
                    if np.isfinite(info[0]) and 0.0 <= info[0] <= self.gate_d2
                ],
                key=lambda item: item[1],
            )
            for per in cache
        ]

        depth_limit = min(len(scan), max(1, self.config.jcbb_max_depth))
        state = {"nodes": 0, "limit_hit": False, "best": [], "best_d2": float("inf")}

        def search(i: int, assigned: list, used_lid: set, d2: float):
            # 分支界限：已经找到 len(best) 对时，若“已配对 + 剩余量测”也超不过它，
            # 或最多只能打平而当前联合 d2 又不更小，就没有继续找的必要。
            # （前提：往配对集合里加一对不会让联合马氏距离变小。）
            depth_max = min(depth_limit, len(assigned) + (len(scan) - i))
            if depth_max < len(state["best"]):
                return
            if depth_max == len(state["best"]) and state["best_d2"] <= d2:
                return
            if state["nodes"] > self.config.jcbb_branch_limit:
                state["limit_hit"] = True
                return
            state["nodes"] += 1
            if i >= len(scan) or len(assigned) >= depth_limit:
                # d2 是走到这个叶子时算过的联合马氏距离，这里不再重算
                self._consider(assigned, d2, state)
                return
            for lid, _d2 in cand[i]:
                if lid in used_lid:
                    continue
                trial = assigned + [(i, lid)]
                joint = self._joint_d2(estimator, cache, trial)
                if joint < 0.0 or joint > chi2_quantile(2 * len(trial),
                                                       self.config.jcbb_gate_level):
                    continue
                used_lid.add(lid)
                search(i + 1, trial, used_lid, joint)
                used_lid.discard(lid)
                if state["limit_hit"]:
                    return
            search(i + 1, assigned, used_lid, d2)

        search(0, [], set(), 0.0)

        if state["limit_hit"]:
            out = self.fallback.associate_scan(estimator, scan)
            for res in out:
                res.fallback = True
                res.method = "jcbb->nn(limit)"
            return out

        best = state["best"]
        matched = dict(best)
        results = []
        for i, m in enumerate(scan):
            items = cand[i]
            if i in matched:
                d2 = next((d for lid, d in items if lid == matched[i]), float("nan"))
                results.append(
                    AssociationResult(
                        "matched", matched[i], d2, items, self.name,
                        joint_d2=state["best_d2"], n_pairs=len(best),
                    )
                )
            elif items:
                results.append(
                    AssociationResult("rejected", None, items[0][1], items, self.name)
                )
            else:
                results.append(AssociationResult("new", None, float("nan"), items, self.name))
        return results

    # ---- 内部 ----
    def _consider(self, assigned, d2, state):
        if not assigned:
            return
        if len(assigned) > len(state["best"]) or (
            len(assigned) == len(state["best"]) and d2 < state["best_d2"]
        ):
            state["best"] = list(assigned)
            state["best_d2"] = d2

    def _linearize_scan(self, estimator, scan) -> list:
        """一次扫描内每个 (测量, 地标) 只线性化一次。

        JCBB 在几乎每个分支节点上都要算联合马氏距离；若在节点里重调观测模型，
        一次扫描的模型求值会放大到上万次（实测是全序列的第一瓶颈）。
        """
        return [
            {lid: estimator.linearize(m.z, lid, m.ctx) for lid in estimator.landmark_ids()}
            for m in scan
        ]

    def _joint_d2(self, estimator, cache, assigned) -> float:
        """联合马氏距离平方：按 (体姿态 + 涉及地标) 子块重建 S，h 与 R 取自扫描缓存。"""
        if not assigned:
            return 0.0
        lids = sorted({lid for _i, lid in assigned})
        idx = list(range(3))
        cols = {}
        for lid in lids:
            # landmark_slice 返回的是 (start, end)，end 是开区间端点，不能当索引用
            start, end = estimator.landmark_slice(lid)
            cols[lid] = len(idx)
            idx.extend(range(start, end))
        p_sub = estimator.cov[np.ix_(idx, idx)]
        m_count = len(assigned)
        h = np.zeros((2 * m_count, len(idx)), dtype=float)
        nu = np.zeros(2 * m_count, dtype=float)
        r = np.zeros((2 * m_count, 2 * m_count), dtype=float)
        for row, (i, lid) in enumerate(assigned):
            _d2, nu_i, h_x, h_m, r_i = cache[i][lid]
            nu[2 * row: 2 * row + 2] = nu_i
            h[2 * row: 2 * row + 2, 0:3] = h_x
            col = cols[lid]
            h[2 * row: 2 * row + 2, col: col + 2] = h_m
            r[2 * row: 2 * row + 2, 2 * row: 2 * row + 2] = r_i
        s = h @ p_sub @ h.T + r
        return mahalanobis_d2(nu, s)
