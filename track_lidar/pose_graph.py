"""SE(2) 位姿图与回环：只用"机体系量测点 + 轮速边"，不用 EKF 的全局地图。

- 位姿约定与平台一致：机体 x 向前、y 向左，`compose(a, b)` 表示 b 在 a 机体系下的位姿。
- 回环边由两条关键帧之间共享地标的**机体系点集**配准得到（Umeyama 2D 闭式），
  两点集都来自量测本身，因此与 EKF 的全局地图无关，避免循环论证。
- 未知量是每个关键帧在 EKF 位姿上的**局部位姿修正** δ，因此没有回环边时解停留在
  EKF 轨迹上，修正量只来自回环（E1 第三列与第二列可比）。
- 雅可比用中心差分数值解，避免手写 SE(2) 雅可比出错；规模是 O(K^2) 稠密解，
  K 是几百个关键帧，时间预算内够用（报告里写明复杂度和为什么不用稀疏）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .platform_link import wrap_angle


def compose(a, b) -> np.ndarray:
    """a ⊕ b：b 在 a 机体系下的位姿 → 世界系位姿。"""
    a = np.asarray(a, dtype=float).reshape(3)
    b = np.asarray(b, dtype=float).reshape(3)
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array(
        [a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap_angle(a[2] + b[2])],
        dtype=float,
    )


def inverse(a) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(3)
    c, s = np.cos(-a[2]), np.sin(-a[2])
    return np.array([c * (-a[0]) - s * (-a[1]), s * (-a[0]) + c * (-a[1]), wrap_angle(-a[2])],
                    dtype=float)


def relative(a, b) -> np.ndarray:
    """b 在 a 机体系下的位姿。"""
    return compose(inverse(a), b)


def align_points(points_a, points_b, sigma_p: float = 0.05, spread_floor: float = 0.1):
    """已知对应的两点集配准（Umeyama 2D 闭式）。

    返回 (relative_pose of frame a in frame b, rms, information 3x3, n)。
    `points_a` 与 `points_b` 是同一批地标分别在 a、b 机体系下的 xy。
    """
    a = np.asarray(points_a, dtype=float).reshape(-1, 2)
    b = np.asarray(points_b, dtype=float).reshape(-1, 2)
    n = a.shape[0]
    if n < 3 or b.shape[0] != n:
        return np.zeros(3), float("inf"), np.zeros((3, 3)), n

    pa = a - a.mean(axis=0)
    pb = b - b.mean(axis=0)
    h = pa.T @ pb
    u, _s, vt = np.linalg.svd(h)
    rot = vt.T @ u.T
    if np.linalg.det(rot) < 0:
        vt = vt.copy()
        vt[-1, :] = -vt[-1, :]
        rot = vt.T @ u.T
    dth = float(np.arctan2(rot[1, 0], rot[0, 0]))
    t = b.mean(axis=0) - rot @ a.mean(axis=0)

    res = pb - pa @ rot.T
    rms = float(np.sqrt(np.mean(np.sum(res * res, axis=1))))

    spread2 = float(np.mean(np.sum(pa * pa, axis=1)))
    spread2 = max(spread2, spread_floor)
    sigma_t2 = sigma_p ** 2 / n
    sigma_th2 = sigma_p ** 2 / (n * spread2)
    info = np.diag([1.0 / sigma_t2, 1.0 / sigma_t2, 1.0 / sigma_th2])
    return np.array([t[0], t[1], dth], dtype=float), rms, info, n


def ominus(pose_a, pose_b):
    """两世界系位姿之间的相对位姿。"""
    return relative(pose_a, pose_b)


@dataclass
class PoseEdge:
    i: int
    j: int
    dz: np.ndarray
    info: np.ndarray
    kind: str = "odom"
    rms: float = float("nan")
    n_shared: int = 0
    chi2: float = float("nan")


@dataclass
class PoseGraph:
    """增量位姿图：未知量是每个关键帧上的局部位姿修正 δ。"""

    base_poses: np.ndarray                       # (K, 3) EKF 关键帧位姿（初值就是它）
    edges: list = field(default_factory=list)
    fix_first: bool = True
    # 每个节点的先验（3x3 信息矩阵）：把 EKF 位姿当成一个量测，而不是单纯初值。
    # 没有先验时优化器会把节点拉到只满足里程计边的解（实测退化成纯里程计轨迹）。
    node_priors: list = field(default_factory=list)

    def __post_init__(self):
        # 调用方常直接给 [kf.pose, ...]（list）；内部一律按数组用，
        # 否则 optimize 里的 base_poses.shape 会炸。
        self.base_poses = np.asarray(self.base_poses, dtype=float)
        if self.node_priors:
            self.node_priors = [np.asarray(pi, dtype=float).reshape(3, 3)
                                for pi in self.node_priors]

    def add_edge(self, i, j, dz, info, kind="odom", rms=float("nan"), n_shared=0):
        self.edges.append(PoseEdge(i, j, np.asarray(dz, dtype=float).reshape(3),
                                   np.asarray(info, dtype=float), kind, rms, n_shared))

    def node_pose(self, index, delta) -> np.ndarray:
        return compose(self.base_poses[index], delta)

    def residuals(self, delta) -> np.ndarray:
        return np.asarray([self._edge_residual(delta, e) for e in self.edges],
                          dtype=float).reshape(-1, 3)

    def chi2(self, delta) -> float:
        r = self.residuals(delta)
        w = 0.0
        for k, e in enumerate(self.edges):
            w += float(r[k] @ e.info @ r[k])
        for idx, info in enumerate(self.node_priors):
            d = delta[idx]
            w += float(d @ info @ d)
        return w

    def prior_chi2(self, delta) -> float:
        """只看节点先验项的加权平方（诊断用）。"""
        w = 0.0
        for idx, info in enumerate(self.node_priors):
            d = delta[idx]
            w += float(d @ info @ d)
        return w

    def edge_chi2(self, delta) -> np.ndarray:
        """每条边的加权残差平方（用来找对不上的回环边）。"""
        r = self.residuals(delta)
        return np.array([float(r[k] @ e.info @ r[k]) for k, e in enumerate(self.edges)])

    def prune_edges(self, delta, gate: float = 11.34, kinds=("loop",)) -> int:
        """剔除优化后残差仍超门限的边（默认只删回环边），返回删除条数。

        门限默认 χ²(0.99, dof=3)=11.34：真回环边在优化后残差应该很小，
        留下来的大残差基本都是错的配准或错的地标 id。
        """
        w = self.edge_chi2(delta)
        keep = [k for k, e in enumerate(self.edges)
                if not (e.kind in kinds and float(w[k]) > gate)]
        removed = len(self.edges) - len(keep)
        self.edges = [self.edges[k] for k in keep]
        return removed

    def optimize(self, iterations: int = 30, damping: float = 1e-6, verbose: bool = False):
        """高斯-牛顿（数值雅可比 + Levenberg 阻尼）。返回每轮 chi2。"""
        k_nodes = self.base_poses.shape[0]
        delta = np.zeros((k_nodes, 3), dtype=float)
        history = [self.chi2(delta)]
        step_size = 1e-6

        for _ in range(int(iterations)):
            h_mat = np.zeros((3 * k_nodes, 3 * k_nodes), dtype=float)
            g_vec = np.zeros(3 * k_nodes, dtype=float)
            for k, e in enumerate(self.edges):
                ji, jj = self._numeric_jacobian(delta, e, step_size)
                r = self._edge_residual(delta, e)
                blocks = ((e.i, ji), (e.j, jj))
                for a_idx, ja in blocks:
                    g_vec[3 * a_idx:3 * a_idx + 3] += ja.T @ e.info @ r
                    for b_idx, jb in blocks:
                        h_mat[3 * a_idx:3 * a_idx + 3, 3 * b_idx:3 * b_idx + 3] += ja.T @ e.info @ jb
            if self.fix_first:
                h_mat[0:3, :] = 0.0
                h_mat[:, 0:3] = 0.0
                h_mat[0:3, 0:3] = np.eye(3)
                g_vec[0:3] = 0.0
            for idx, info in enumerate(self.node_priors):
                if self.fix_first and idx == 0:
                    continue
                blk = slice(3 * idx, 3 * idx + 3)
                h_mat[blk, blk] += info
                g_vec[blk] += info @ delta[idx]
            h_mat += np.eye(3 * k_nodes) * damping
            try:
                step = np.linalg.solve(h_mat, -g_vec)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(step)):
                break
            trial = delta + step.reshape(k_nodes, 3)
            if self.fix_first:
                trial[0] = 0.0
            new_chi2 = self.chi2(trial)
            if new_chi2 <= history[-1] + 1e-12:
                delta = trial
                history.append(new_chi2)
            else:
                damping *= 4.0
                history.append(history[-1])
                if damping > 1e6:
                    break
            if verbose:
                print(f"[pose_graph] iter {len(history) - 1}: chi2 = {history[-1]:.4f}")
        return delta, history

    # ---- 内部 ----
    def _numeric_jacobian(self, delta, edge: PoseEdge, step: float = 1e-6):
        """残差对 δ_i、δ_j 的 3x3 雅可比（中心差分）。"""
        ji = np.zeros((3, 3), dtype=float)
        jj = np.zeros((3, 3), dtype=float)
        base_i = delta[edge.i].copy()
        base_j = delta[edge.j].copy()
        for c in range(3):
            h = step * max(1.0, abs(float(base_i[c])))
            d = delta.copy()
            d[edge.i] = base_i
            d[edge.i][c] = base_i[c] + h
            ri_p = self._edge_residual(d, edge)
            d[edge.i][c] = base_i[c] - h
            ri_m = self._edge_residual(d, edge)
            ji[:, c] = (ri_p - ri_m) / (2.0 * h)

            d2 = delta.copy()
            d2[edge.j] = base_j
            d2[edge.j][c] = base_j[c] + h
            rj_p = self._edge_residual(d2, edge)
            d2[edge.j][c] = base_j[c] - h
            rj_m = self._edge_residual(d2, edge)
            jj[:, c] = (rj_p - rj_m) / (2.0 * h)
        return ji, jj

    def _edge_residual(self, delta, edge: PoseEdge) -> np.ndarray:
        ta = self.node_pose(edge.i, delta[edge.i])
        tb = self.node_pose(edge.j, delta[edge.j])
        err = ominus(ta, tb) - edge.dz
        err[2] = wrap_angle(err[2])
        c, s = np.cos(-edge.dz[2]), np.sin(-edge.dz[2])
        return np.array([c * err[0] - s * err[1], s * err[0] + c * err[1], err[2]], dtype=float)


def interpolate_corrections(times, kf_times, kf_delta) -> np.ndarray:
    """把关键帧上的修正插到任意时刻：位移线性、角度走最短弧。"""
    times = np.asarray(times, dtype=float).reshape(-1)
    kf_times = np.asarray(kf_times, dtype=float).reshape(-1)
    kf_delta = np.asarray(kf_delta, dtype=float)
    out = np.zeros((times.shape[0], 3), dtype=float)
    idx = np.searchsorted(kf_times, times, side="right") - 1
    idx = np.clip(idx, 0, kf_times.shape[0] - 1)
    out[:] = kf_delta[idx]
    inner = (idx >= 0) & (idx + 1 < kf_times.shape[0])
    for pos in np.flatnonzero(inner):
        a = idx[pos]
        span = kf_times[a + 1] - kf_times[a]
        w = 0.0 if span <= 0 else (times[pos] - kf_times[a]) / span
        w = min(max(w, 0.0), 1.0)
        out[pos, :2] = (1.0 - w) * kf_delta[a, :2] + w * kf_delta[a + 1, :2]
        dth = wrap_angle(kf_delta[a + 1, 2] - kf_delta[a, 2])
        out[pos, 2] = wrap_angle(kf_delta[a, 2] + w * dth)
    return out


def apply_corrections(times, poses, kf_times, kf_delta) -> np.ndarray:
    """带修正的稠密轨迹：T(t) ⊕ δ(t)，δ 在机体系里缓慢变化（报告写明的近似）。"""
    poses = np.asarray(poses, dtype=float)
    deltas = interpolate_corrections(times, kf_times, kf_delta)
    out = np.empty_like(poses)
    for i in range(poses.shape[0]):
        out[i] = compose(poses[i], deltas[i])
    return out


def point_spread(points) -> float:
    """点集在最弱方向上的分布（米）：0 表示全挤成一点或近共线。

    取 2x2 散布矩阵最小特征值的平方根，用来拒掉“扎堆、近共线”的共视点组：
    这种组配准残差很小，但转角几乎没有信息，容易被当成好回环边。
    """
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if p.shape[0] < 3:
        return 0.0
    pc = p - p.mean(axis=0)
    ev = np.linalg.eigvalsh(pc.T @ pc / p.shape[0])
    return float(np.sqrt(max(float(ev[0]), 0.0)))


def detect_loops(keyframes, min_gap_s: float, min_shared: int, max_rms: float,
                 max_edges: int, sigma_p: float = 0.05,
                 min_spread: float = 0.4, per_kf_max: int = 3):
    """关键帧两两检测：时间隔得远、共享地标够多、分布够开、配准残差够小。

    方向：`align_points` 返回 T_ba（a 系坐标 → b 系坐标，即 ominus(pose_j, pose_i)）；
    位姿图的边要的是 ominus(pose_i, pose_j)（i→j 在 i 系里的相对运动），两者互为
    逆，必须再取一次 inverse。漏掉这一步会让所有回环边方向相反（实测整条轨迹被拉
    到 ATE 28 m）。
    """
    cands = []
    for j in range(len(keyframes)):
        kf_j = keyframes[j]
        for i in range(j):
            kf_i = keyframes[i]
            if kf_j.t - kf_i.t < min_gap_s:
                continue
            shared = sorted(set(kf_i.points) & set(kf_j.points))
            if len(shared) < min_shared:
                continue
            pa = np.array([kf_i.points[lid] for lid in shared], dtype=float)
            pb = np.array([kf_j.points[lid] for lid in shared], dtype=float)
            if point_spread(pa) < min_spread or point_spread(pb) < min_spread:
                continue
            rel, rms, info, n = align_points(pa, pb, sigma_p=sigma_p)
            if not np.isfinite(rms) or rms > max_rms:
                continue
            cands.append((float(rms), i, j, inverse(rel), info, n))
    # 只留配准残差最小的若干条，并限制同一关键帧挂的条数
    cands.sort(key=lambda c: c[0])
    edges, per_kf = [], {}
    for rms, i, j, dz, info, n in cands:
        if len(edges) >= max_edges:
            break
        if per_kf.get(j, 0) >= per_kf_max:
            continue
        per_kf[j] = per_kf.get(j, 0) + 1
        edges.append({
            "i": i, "j": j, "dz": dz, "info": info, "rms": rms,
            "n_shared": n, "kind": "loop",
        })
    return edges


def odometry_edge(keyframe_prev, keyframe_next, sigma_trans: float, sigma_rot: float):
    """相邻关键帧的轮速边：测量值取轮速累积，信息矩阵按步数累积。"""
    steps = max(1, int(keyframe_next.odom_steps))
    info = np.diag([
        1.0 / (steps * sigma_trans ** 2),
        1.0 / (steps * sigma_trans ** 2),
        1.0 / (steps * sigma_rot ** 2),
    ])
    return np.asarray(keyframe_next.odom_rel, dtype=float).copy(), info, steps
