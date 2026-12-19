"""SE(3) 小工具：四元数、指数映射、TUM 读写、刚体对齐。

平面（SE(2)）版本的同类工具在 `track_lidar/pose_graph.py:20-43`，这里不重复；
本模块只给 track_lidar/ntuviral/ 下的三维代码用。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def expm_so3(w: np.ndarray) -> np.ndarray:
    """罗德里格斯公式，w 是旋转向量。"""
    w = np.asarray(w, dtype=float).reshape(3)
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    W = skew(w)
    return np.eye(3) + (np.sin(th) / th) * W + ((1.0 - np.cos(th)) / th ** 2) * (W @ W)


def se3_direct(xi: np.ndarray) -> np.ndarray:
    """直接参数化 ξ=[ω, v]：p' = exp([ω]×) p + v。

    与「旋量参数化 ξ=[ω, μ]（平移列是 V·μ）」不同，本函数是 ICP 增量左乘用的那种。
    """
    xi = np.asarray(xi, dtype=float).reshape(6)
    T = np.eye(4)
    T[:3, :3] = expm_so3(xi[:3])
    T[:3, 3] = xi[3:]
    return T


def se3_twist(xi: np.ndarray) -> np.ndarray:
    """旋量参数化 ξ=[ω, μ]，exp(ξ) = [[R, V·μ],[0,1]]（需要时用，ICP 里不用）。"""
    xi = np.asarray(xi, dtype=float).reshape(6)
    w, mu = xi[:3], xi[3:]
    th = float(np.linalg.norm(w))
    W = skew(w)
    T = np.eye(4)
    T[:3, :3] = expm_so3(w)
    if th < 1e-12:
        T[:3, 3] = mu
    else:
        V = (np.eye(3) + ((1.0 - np.cos(th)) / th ** 2) * W
             + ((th - np.sin(th)) / th ** 3) * (W @ W))
        T[:3, 3] = V @ mu
    return T


def log_so3(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 → 旋转向量，取 θ ∈ [0, π]。"""
    R = np.asarray(R, dtype=float)
    tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    th = float(np.arccos(tr))
    if th < 1e-9:
        return np.zeros(3)
    if abs(th - np.pi) < 1e-6:
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] > 0:
            axis = axis * np.sign(R[(k + 1) % 3, k] if axis[(k + 1) % 3] > 0 else 1.0)
        axis = axis / max(1e-12, float(np.linalg.norm(axis)))
        return th * axis
    return (th / (2.0 * np.sin(th))) * np.array([R[2, 1] - R[1, 2],
                                                R[0, 2] - R[2, 0],
                                                R[1, 0] - R[0, 1]])


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(…, 4) 的 (qx,qy,qz,qw) → (…, 3, 3)。"""
    q = np.asarray(q, dtype=float)
    single = q.ndim == 1
    q = np.atleast_2d(q)
    n = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(n > 0, n, 1.0)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((q.shape[0], 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R[0] if single else R


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """(…, 3, 3) → (…, 4) 的 (qx,qy,qz,qw)，用 trace 分支的稳定写法。"""
    R = np.asarray(R, dtype=float)
    single = R.ndim == 2
    R = np.atleast_3d(R).reshape(-1, 3, 3)
    out = np.empty((R.shape[0], 4))
    for i, m in enumerate(R):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            out[i] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
                      (m[1, 0] - m[0, 1]) / s, 0.25 * s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            out[i] = [0.25 * s, (m[0, 1] + m[1, 0]) / s,
                      (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            out[i] = [(m[0, 1] + m[1, 0]) / s, 0.25 * s,
                      (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            out[i] = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s,
                      0.25 * s, (m[1, 0] - m[0, 1]) / s]
    n = np.linalg.norm(out, axis=1, keepdims=True)
    out = out / np.where(n > 0, n, 1.0)
    out[out[:, 3] < 0] *= -1.0  # w ≥ 0，避免同一姿态两个表示
    return out[0] if single else out


def write_tum(path: str | Path, times: np.ndarray, poses: np.ndarray) -> None:
    """TUM 八列：t x y z qx qy qz qw。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.asarray(times, dtype=float).reshape(-1)
    poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
    quats = matrix_to_quat(poses[:, :3, :3]) if poses.shape[0] else np.zeros((0, 4))
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("# TUM 轨迹：t x y z qx qy qz qw（时间单位秒，姿态 q_body_to_world）\n")
        for t, p, q in zip(times, poses[:, :3, 3], quats):
            fh.write(f"{t:.6f} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} "
                     f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")


def umeyama_rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """最小二乘刚体变换（不带尺度）：p_dst ≈ R @ p_src + t。

    Returns: (R, t)
    """
    src = np.asarray(src, dtype=float).reshape(-1, 3)
    dst = np.asarray(dst, dtype=float).reshape(-1, 3)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("刚体对齐需要两组同形状、至少 3 个点")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    H = (dst - mu_d).T @ (src - mu_s)
    U, _, Vt = np.linalg.svd(H)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    t = mu_d - R @ mu_s
    return R, t


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(4,4) 变换作用到 (N,3) 点上。"""
    points = np.asarray(points, dtype=float)
    return points @ np.asarray(T, dtype=float)[:3, :3].T + np.asarray(T, dtype=float)[:3, 3]
