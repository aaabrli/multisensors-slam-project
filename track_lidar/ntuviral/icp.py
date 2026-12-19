"""体素平面地图 + 点面 ICP（A 线 E7 用）。

地图把世界点云按固定边长体素聚合，每个体素存点数与一阶/二阶矩，
需要时（并且只在体素被更新后）算出最小特征值方向作为平面法向与「是否够平」。
配准用点面残差 + Huber 权重，每次解 6 自由度增量左乘到世界位姿上。

与仿真主线（track_lidar/ekf_slam.py 的 EKF + 关联）的关系：这里是另一条前端，
不涉及路标、不涉及数据关联，纯粹几何配准；两者共用的是 pose_graph 里的 SE(3) 工具。
"""

from __future__ import annotations

import numpy as np

from .se3 import se3_direct, transform_points

K = 1 << 21                      # 每轴最多 2^21 格（约 ±100 万格、够 ±80 km@0.8 m）
_K2 = K * K
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def voxel_key(points: np.ndarray, size: float, origin: np.ndarray | None = None) -> np.ndarray:
    """把点落到体素键上（同一个体素 ⇔ 同一个键，且键是有序整数）。"""
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    q = np.floor((np.asarray(points, dtype=float) - origin) / float(size)).astype(np.int64)
    return (q[:, 0] * K + q[:, 1]) * K + q[:, 2]


def downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """按体素取均值降采样（voxel<=0 时原样返回）。"""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if voxel is None or voxel <= 0 or points.shape[0] == 0:
        return points
    keys = voxel_key(points, voxel)
    uniq, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv, minlength=uniq.size).astype(float)
    mean = np.stack([np.bincount(inv, weights=points[:, a], minlength=uniq.size) / cnt
                     for a in range(3)], axis=1)
    return mean


class PlaneMap:
    """增量式体素平面地图。

    参数：size 体素边长；min_points 体素至少这么多点才算平面；
    planarity 最小/次小特征值之比上限（越小平坦要求越严）；
    lambda_min_max 最小特征值（方差，m²）上限；
    sheet_ratio 次小/最大特征值之比下限——用来剔掉「一条线」那种退化体素
    （它在最小与次小方向上都几乎没有厚度，法向根本不可信）。
    """

    def __init__(self, size: float = 0.8, min_points: int = 8,
                 planarity: float = 0.1, lambda_min_max: float = 0.01,
                 sheet_ratio: float = 0.05, neighbour_res: float = 0.4):
        self.size = float(size)
        self.min_points = int(min_points)
        self.planarity = float(planarity)
        self.lambda_min_max = float(lambda_min_max)
        self.sheet_ratio = float(sheet_ratio)
        # 邻居体素候选的点面残差上限，单位是「体素边长」的倍数。
        # 同一张面上的邻居给出的残差接近 0（点面距离只看垂直方向，与横向无关），
        # 而「自己那格是地面与墙的拐角、邻居那格是另一张垂直面」会给出约 0.5 倍体素边长的残差。
        # 不设这个上限时，墙角附近属于墙的点会被吸附到楼下的地面，整帧被往下拉。
        self.neighbour_res = float(neighbour_res)
        self.origin = np.zeros(3)
        z = np.zeros
        self.keys = z(0, dtype=np.int64)
        self.count = z(0)
        self.total = z((0, 3))
        self.outer = z((0, 6))
        self.mean = z((0, 3))
        self.normal = z((0, 3))
        self.valid = z(0, dtype=bool)
        self.dirty = z(0, dtype=bool)
        offs = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                if (dx, dy, dz) != (0, 0, 0)]
        self._offsets_neighbour = np.asarray([dx * _K2 + dy * K + dz for dx, dy, dz in offs],
                                             dtype=np.int64)

    # ---------------------------------------------------------------- 写入
    def add(self, points: np.ndarray) -> None:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if points.shape[0] == 0:
            return
        keys = voxel_key(points, self.size, self.origin)
        uniq, inv = np.unique(keys, return_inverse=True)
        n_new = uniq.size
        cnt = np.bincount(inv, minlength=n_new).astype(float)
        tot = np.stack([np.bincount(inv, weights=points[:, a], minlength=n_new) for a in range(3)], axis=1)
        out = np.stack([np.bincount(inv, weights=points[:, i] * points[:, j], minlength=n_new)
                        for i, j in _PAIRS], axis=1)
        n_old = self.keys.size
        if n_old:
            pos = np.searchsorted(self.keys, uniq)
            pos_c = np.clip(pos, 0, n_old - 1)
            matched = (pos < n_old) & (self.keys[pos_c] == uniq)
            tgt = pos_c[matched]
            self.count[tgt] += cnt[matched]
            self.total[tgt] += tot[matched]
            self.outer[tgt] += out[matched]
            self.dirty[tgt] = True
            fresh = ~matched
        else:
            fresh = np.ones(n_new, dtype=bool)
        if fresh.any():
            m = int(fresh.sum())
            self.keys = np.concatenate([self.keys, uniq[fresh]])
            self.count = np.concatenate([self.count, cnt[fresh]])
            self.total = np.concatenate([self.total, tot[fresh]])
            self.outer = np.concatenate([self.outer, out[fresh]])
            self.mean = np.concatenate([self.mean, np.zeros((m, 3))])
            self.normal = np.concatenate([self.normal, np.zeros((m, 3))])
            self.valid = np.concatenate([self.valid, np.zeros(m, dtype=bool)])
            self.dirty = np.concatenate([self.dirty, np.ones(m, dtype=bool)])
            order = np.argsort(self.keys, kind="stable")
            for name in ("keys", "count", "total", "outer", "mean", "normal", "valid", "dirty"):
                setattr(self, name, getattr(self, name)[order])
        self._update_normals()

    def _update_normals(self) -> None:
        """只对脏体素算平面与法向（一次批量 eigh）。"""
        idx = np.flatnonzero(self.dirty)
        if idx.size == 0:
            return
        n = self.count[idx]
        mu = self.total[idx] / n[:, None]
        self.mean[idx] = mu
        raw = self.outer[idx] / n[:, None]
        cov = np.empty((idx.size, 3, 3))
        cov[:, 0, 0] = raw[:, 0] - mu[:, 0] * mu[:, 0]
        cov[:, 1, 1] = raw[:, 1] - mu[:, 1] * mu[:, 1]
        cov[:, 2, 2] = raw[:, 2] - mu[:, 2] * mu[:, 2]
        cov[:, 0, 1] = cov[:, 1, 0] = raw[:, 3] - mu[:, 0] * mu[:, 1]
        cov[:, 0, 2] = cov[:, 2, 0] = raw[:, 4] - mu[:, 0] * mu[:, 2]
        cov[:, 1, 2] = cov[:, 2, 1] = raw[:, 5] - mu[:, 1] * mu[:, 2]
        w, v = np.linalg.eigh(np.clip(cov, 0.0, None))
        self.normal[idx] = v[:, :, 0]
        self.valid[idx] = ((n >= self.min_points)
                           & (w[:, 0] <= self.planarity * w[:, 1] + 1e-15)
                           & (w[:, 0] <= self.lambda_min_max)
                           & (w[:, 1] >= self.sheet_ratio * np.maximum(w[:, 2], 1e-18)))
        self.dirty[idx] = False

    # ---------------------------------------------------------------- 查询
    def query(self, points: np.ndarray, use_neighbours: bool = True
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """给每个点找它所在体素的平面；该体素不是平面时再查 26 个邻居。

        先查自己的体素（一次 searchsorted 就够），只有没找到平面的点才去查邻居，
        这样每帧的开销基本是「点数 × 一次查找」而不是 ×27。
        邻居候选要满足 |残差| < neighbour_res × size，防止把点吸到相邻的垂直面上
        （见构造函数里 neighbour_res 的说明）。

        Returns: (mean, normal, ok, residual)，都是逐点数组；ok=False 的行别用。
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        n = points.shape[0]
        if n == 0:
            return (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, bool), np.zeros(0))
        if self.keys.size == 0:
            return (np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, bool), np.zeros(n))
        best_res = np.full(n, np.inf)
        best_idx = np.full(n, -1, dtype=np.int64)

        def lookup(kv: np.ndarray) -> np.ndarray:
            pos = np.searchsorted(self.keys, kv)
            pos_c = np.clip(pos, 0, self.keys.size - 1)
            hit = (pos < self.keys.size) & (self.keys[pos_c] == kv)
            return np.where(hit, pos_c, -1)

        def offer(mi: np.ndarray, point_idx: np.ndarray, gate: float) -> None:
            """把候选体素 mi 与点 point_idx 配对，只保留「够平」且残差小于 gate 的候选。"""
            good = (mi >= 0) & self.valid[np.where(mi >= 0, mi, 0)]
            if not good.any():
                return
            pt = point_idx[good]
            mj = mi[good]
            d = points[pt] - self.mean[mj]
            r = np.abs(np.einsum("ij,ij->i", d, self.normal[mj]))
            if np.isfinite(gate):
                near = r < gate
                pt, mj, r = pt[near], mj[near], r[near]
                if pt.size == 0:
                    return
            better = r < best_res[pt]
            if better.any():
                bp = pt[better]
                best_res[bp] = r[better]
                best_idx[bp] = mj[better]

        keys = voxel_key(points, self.size, self.origin)
        all_idx = np.arange(n)
        offer(lookup(keys), all_idx, np.inf)                    # 自己的体素：残差上限交给调用方
        if use_neighbours:
            gate = self.neighbour_res * self.size
            missing = np.flatnonzero(best_idx < 0)
            for off in self._offsets_neighbour:
                if missing.size == 0:
                    break
                offer(lookup(keys[missing] + off), missing, gate)
                missing = np.flatnonzero(best_idx < 0)
        found = best_idx >= 0
        mean = np.zeros((n, 3))
        normal = np.zeros((n, 3))
        mean[found] = self.mean[best_idx[found]]
        normal[found] = self.normal[best_idx[found]]
        return mean, normal, found, np.where(found, best_res, np.nan)

    def stats(self) -> dict:
        return {"voxels": int(self.keys.size), "planar": int(self.valid.sum()),
                "points": float(self.count.sum())}


def icp_scan_to_map(map_: PlaneMap, pts_local: np.ndarray, T_init: np.ndarray,
                    max_iter: int = 12, max_res: float = 1.0, huber: float = 0.4,
                    tol: float = 1e-4, min_pairs: int = 20, lam0: float = 1e-3,
                    max_step_rot: float = 0.05, max_step_trans: float = 0.3
                    ) -> tuple[np.ndarray, dict]:
    """点面 ICP：把机体系点云配到世界地图上（跟踪口径，初值误差远小于体素边长）。

    增量定义在机体（局部）系，更新写成 T ← T · exp(ξ)：p_w' = R_wb(R(ω)p_b + v) + t_wb，
    于是雅可比用局部点与旋转到局部系的法向：J = [ p_b × (R_wbᵀ n) , R_wbᵀ n ]。
    解算用列文伯格-马夸尔特（失败就加大阻尼重试）并限幅，避免弱约束方向被噪声推飞。

    T_init 是世界位姿 T_wb（机体系 → 世界系）；返回 (T_wb, info)。
    info 里有 iters / pairs / res_mean / converged，用来做一致性检查。
    """
    pts_local = np.asarray(pts_local, dtype=float).reshape(-1, 3)
    T = np.asarray(T_init, dtype=float).reshape(4, 4).copy()
    info = {"iters": 0, "pairs": 0, "res_mean": float("nan"), "converged": False}
    if pts_local.shape[0] == 0:
        return T, info

    def linearize(Tcur: np.ndarray):
        """在当前位姿上取对应、算残差与雅可比；对应点太少就返回 None。"""
        P = transform_points(Tcur, pts_local)
        mean, normal, ok, res = map_.query(P)
        # query 返回的 res 是 |有符号残差|；下面的 J 是「有符号残差」的雅可比。
        # 两者混用会让负残差那半边的梯度翻号：本数据上负残差占六成，
        # b 里正负两半互相抵消，解算器在离真值几厘米处假收敛（实测 0.0289 m 停住、
        # 而指向真值的增量会让代价从 35.77 单调降到 18.82）。
        signed = np.einsum("ij,ij->i", P - mean, normal)
        keep = ok & (np.abs(res) < max_res)
        n_keep = int(keep.sum())
        if n_keep < min_pairs:
            return {"n": n_keep, "r": np.zeros(0), "J": np.zeros((0, 6)),
                    "cost": float("inf")}
        r = signed[keep]
        # 世界法向转到机体系：行向量左乘 R^T，即 v @ R（写成 v @ R.T 会得到 R·n，是错的，
        # 有限差分核对见 tests/test_ntuviral_icp.py::TestIcpJacobian）。
        n_local = normal[keep] @ Tcur[:3, :3]
        J = np.empty((n_keep, 6))
        J[:, :3] = np.cross(pts_local[keep], n_local)
        J[:, 3:] = n_local
        return {"n": n_keep, "r": r, "J": J, "cost": float(np.sum(r * r))}

    lin = linearize(T)
    info.update(pairs=lin["n"])
    if lin["n"] < min_pairs:
        return T, info
    info["res_mean"] = float(np.mean(np.abs(lin["r"])))

    lam_rel = float(lam0)
    for it in range(1, int(max_iter) + 1):
        r, J = lin["r"], lin["J"]
        w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-12))
        A = J.T @ (J * w[:, None])
        b = -(J.T @ (w * r))
        # 阻尼按各维自己的曲率缩放（Marquardt 形式）。用「全场最大对角元」会出问题：
        # 旋转的曲率可达 1e6、平移只有 1e2，统一阻尼会把平移方向淹掉，
        # 解算器于是在离真值几厘米的地方就停住。
        diag_A = np.maximum(np.diag(A), 1e-12)
        improved = False
        for _ in range(6):
            delta = np.linalg.solve(A + lam_rel * np.diag(diag_A), b)
            rot = float(np.linalg.norm(delta[:3]))
            trans = float(np.linalg.norm(delta[3:]))
            if rot > max_step_rot:
                delta[:3] *= max_step_rot / rot
            if trans > max_step_trans:
                delta[3:] *= max_step_trans / trans
            T_new = T @ se3_direct(delta)
            lin_new = linearize(T_new)
            if lin_new["cost"] <= lin["cost"]:
                step = float(np.linalg.norm(delta))
                T, lin = T_new, lin_new
                lam_rel = max(lam_rel / 3.0, 1e-9)
                info.update(iters=it, pairs=lin["n"],
                            res_mean=float(np.mean(np.abs(lin["r"]))),
                            converged=bool(step < tol))
                improved = True
                break
            lam_rel *= 4.0
        if not improved:
            # 加阻尼也找不到更低的代价：已经处在局部极小，不再硬推。
            info["converged"] = True
            break
        if info["converged"]:
            break
    return T, info
