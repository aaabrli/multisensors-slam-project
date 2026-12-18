#!/usr/bin/env python
"""独立复核 A 线 EKF 的单步更新（docs/02 §6 把「EKF 单步」分给 B 方向）。

本团队当前没有名为 B 的 Bot，这一项由 A 按同一口径补做，脚本名保留 B 的所有权。
三条互不依赖的路径：
 1) 观测函数与雅可比：对平台的 range_bearing 做中心差分数值微分得到 H，不用 track_lidar 的解析雅可比；
 2) 后验协方差与增益：信息形式 (P⁻¹ + Hᵀ R⁻¹ H)⁻¹ 与 K = P_post Hᵀ R⁻¹（外加一遍独立重算的 Joseph 形式），
    与估计器的 Joseph 形式逐元素比；
 3) 语义对照：蒙特卡洛采样先验、用平台量测似然加权得到后验均值/协方差，再与估计器比。
另加一条跨 ±π 的方位新息用例。

用法：py -3 -B tools/verify/check_b_ekf_step.py
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from track_lidar import platform_link as _platform_link  # noqa: F401  把 platform/ 放进 sys.path
from slam_platform import range_bearing, wrap_angle
from track_lidar.config import LidarSlamConfig
from track_lidar.ekf_slam import EkfSlam
from track_lidar.obs_model import LidarRangeBearing

R_LIDAR = np.diag([0.05 ** 2, 0.01 ** 2])
FAILURES: list[str] = []


def check(name: str, ok: bool, numbers: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} —— {numbers}")
    if not ok:
        FAILURES.append(name)


# ---------------------------------------------------------------- 独立工具
def h_lidar(x5: np.ndarray) -> np.ndarray:
    """平台口径的观测函数，直接从 range_bearing 写出来。"""
    r, b = range_bearing(np.asarray(x5)[0:3], np.asarray(x5)[3:5])
    return np.array([float(r), float(b)], dtype=float)


def numeric_jacobian(func, x, step: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    jac = np.zeros((func(x).size, x.size), dtype=float)
    for k in range(x.size):
        xp = x.copy()
        xm = x.copy()
        xp[k] += step
        xm[k] -= step
        jac[:, k] = (func(xp) - func(xm)) / (2.0 * step)
    return jac


def wrapped_residual(z, x5, h_func=h_lidar, z_wrap_idx=(1,)) -> np.ndarray:
    nu = np.asarray(z, dtype=float) - np.asarray(h_func(x5), dtype=float)
    out = np.array(nu, dtype=float)
    for k in z_wrap_idx:
        out[k] = float(wrap_angle(nu[k]))          # 方位折到 (-pi, pi]
    return out


def independent_update(x5, p5, z, r_mat, h_func=h_lidar, z_wrap_idx=(1,), state_wrap_idx=(2,)):
    """信息形式；另返回独立重算的 Joseph 形式做第三条对照。"""
    h = numeric_jacobian(h_func, x5)
    nu = wrapped_residual(z, x5, h_func, z_wrap_idx)
    r_inv = np.linalg.inv(r_mat)
    p_post = np.linalg.inv(np.linalg.inv(p5) + h.T @ r_inv @ h)
    k_info = p_post @ h.T @ r_inv
    x_post = np.asarray(x5, dtype=float) + k_info @ nu
    x_post = x_post.copy()
    for k in state_wrap_idx:
        x_post[k] = float(wrap_angle(x_post[k]))

    s_mat = h @ p5 @ h.T + r_mat
    k_joseph = p5 @ h.T @ np.linalg.inv(s_mat)
    i_kh = np.eye(p5.shape[0]) - k_joseph @ h
    p_joseph = i_kh @ p5 @ i_kh.T + k_joseph @ r_mat @ k_joseph.T
    return {"x": x_post, "p": p_post, "k": k_info, "k_joseph": k_joseph,
            "p_joseph": 0.5 * (p_joseph + p_joseph.T), "nu": nu, "h": h}


def frobenius_gap(a, b) -> float:
    """稳定的协方差差距：||a - b||_F / ||b||_F（避免逐元素相对差被近零元素放大）。"""
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) /
                 (np.linalg.norm(np.asarray(b)) + 1e-12))


def build_ekf(pose, landmarks):
    ekf = EkfSlam(config=LidarSlamConfig(), init_pose=pose)
    for lid, lm in enumerate(landmarks):
        ekf.augment(lid, np.array(range_bearing(ekf.pose, lm), dtype=float))
    return ekf


def sub_state(ekf, lid):
    s, e = ekf.landmark_slice(lid)
    cols = np.array([0, 1, 2, s, s + 1], dtype=int)
    return cols, ekf.x[cols].copy(), ekf.P[np.ix_(cols, cols)].copy()


# ---------------------------------------------------------------- 用例一：信息形式 vs 估计器
def case_information_form() -> None:
    print("== 用例一：多维度单步（位姿 3 + 1 个地标 2）==")
    pose = np.array([10.0, 10.0, 0.30])
    landmarks = [np.array([13.0, 11.0]), np.array([7.5, 14.5])]
    ekf = build_ekf(pose, landmarks)
    ekf.P[0:3, 0:3] += np.diag([0.5 ** 2, 0.5 ** 2, np.deg2rad(6.0) ** 2])
    for ds, dth in ((0.1, 0.0), (0.1, 0.02), (0.1, -0.01)):
        ekf.predict(ds, dth)

    cols, x5, p5 = sub_state(ekf, 0)
    z_meas = np.array(range_bearing(ekf.x[0:3], landmarks[0]), dtype=float)
    z_meas[0] += 0.12
    z_meas[1] = float(wrap_angle(z_meas[1] + 0.02))

    ref = independent_update(x5, p5, z_meas, R_LIDAR)

    model = LidarRangeBearing()
    h_ana_x, h_ana_m = model.jacobian(ekf.x[0:3], ekf.x[cols[3:5]].copy())
    h_ana = np.zeros((2, 5))
    h_ana[:, 0:3] = h_ana_x
    h_ana[:, 3:5] = h_ana_m
    err_h = float(np.max(np.abs(h_ana - ref["h"])))
    check("解析雅可比 vs 数值雅可比（平台 range_bearing）", err_h < 1e-7,
          f"最大绝对差 {err_h:.3e}")

    d2 = ekf.update(0, z_meas)
    err_x = float(np.max(np.abs(ekf.x[cols] - ref["x"])))
    err_p = float(np.max(np.abs(ekf.P[np.ix_(cols, cols)] - ref["p"])))
    err_k = float(np.max(np.abs(ref["k"] - ref["k_joseph"])))
    err_pj = float(np.max(np.abs(ref["p"] - ref["p_joseph"])))
    check("估计器单步后验 vs 信息形式", err_x < 1e-9 and err_p < 1e-9,
          f"状态最大差 {err_x:.3e}、协方差最大差 {err_p:.3e}、NIS {d2:.6f}")
    check("信息形式增益 vs 独立重算 Joseph 形式", err_k < 1e-12 and err_pj < 1e-12,
          f"增益最大差 {err_k:.3e}、协方差最大差 {err_pj:.3e}")
    print(f"    新息 nu = {ref['nu']}（估计器残差 = {model.residual(z_meas, x5[0:3], x5[3:5], None)}）")


# ---------------------------------------------------------------- 用例二：蒙特卡洛后验
class PositionModel:
    """线性伪观测：直接测地标的世界 xy（h 与状态线性，没有线性化误差）。"""

    dim_z = 2

    def __init__(self, sigma: float = 0.05):
        self.sigma = float(sigma)

    def residual(self, z, x_v, landmark, ctx=None):
        return np.asarray(z, dtype=float) - np.asarray(landmark, dtype=float)

    def jacobian(self, x_v, landmark, ctx=None):
        return np.zeros((2, 3)), np.eye(2)

    def covariance(self, ctx=None):
        return np.eye(2) * self.sigma ** 2

    def init_inverse(self, z, x_v, ctx=None):
        return np.asarray(z, dtype=float).copy()

    def validate(self, z, x_v, landmark, p_blocks, ctx=None):
        nu = self.residual(z, x_v, landmark, ctx)
        s = np.eye(2) * self.sigma ** 2
        return float(nu @ np.linalg.solve(s, nu)), nu, s

    def linearize(self, z, x_v, landmark, p_blocks, ctx=None):
        d2, nu, s = self.validate(z, x_v, landmark, p_blocks, ctx)
        h_x, h_m = self.jacobian(x_v, landmark, ctx)
        return d2, nu, h_x, h_m, s


def mc_posterior(x5, p5, z, r_mat, h_func, n_samples, seed=0):
    """采样先验 + 量测似然加权，返回 (均值, 协方差, 有效样本数)。"""
    rng = np.random.default_rng(seed)
    smp = x5 + rng.standard_normal((n_samples, 5)) @ np.linalg.cholesky(p5).T
    pred = h_func(smp)
    nu = np.asarray(z, dtype=float) - pred
    if nu.shape[1] > 1:
        nu[:, 1] = np.asarray(wrap_angle(nu[:, 1]))
    quad = np.einsum("ij,jk,ik->i", nu, np.linalg.inv(r_mat), nu)
    w = np.exp(-0.5 * quad)
    w_sum = w.sum()
    w = w / w_sum
    n_eff = 1.0 / float(np.sum(w ** 2))
    mean = w @ smp
    d = smp - mean
    cov = np.einsum("i,ij,ik->jk", w, d, d)
    return mean, 0.5 * (cov + cov.T), n_eff


def h_lidar_batch(smp: np.ndarray) -> np.ndarray:
    dx = smp[:, 3] - smp[:, 0]
    dy = smp[:, 4] - smp[:, 1]
    r = np.hypot(dx, dy)
    bearing = np.asarray(wrap_angle(np.arctan2(dy, dx) - smp[:, 2]))
    return np.stack([r, bearing], axis=1)


def case_monte_carlo(n_samples: int = 600_000) -> None:
    print("== 用例二：蒙特卡洛贝叶斯后验（语义对照）==")

    # (a) 线性伪观测：后验必须是卡尔曼解，差距只应来自蒙特卡洛噪声
    pose = np.array([10.0, 10.0, 0.30])
    lm = np.array([13.0, 11.0])
    model = PositionModel(sigma=0.05)
    ekf = build_ekf(pose, [lm])
    ekf.P[0:3, 0:3] += np.diag([0.3 ** 2, 0.3 ** 2, np.deg2rad(4.0) ** 2])
    cols, x5, p5 = sub_state(ekf, 0)
    z_meas = lm + np.array([0.04, -0.02])
    h_pos = lambda s: np.asarray(s)[3:5]
    ref = independent_update(x5, p5, z_meas, model.covariance(), h_func=h_pos, z_wrap_idx=(), state_wrap_idx=())
    ekf.update(0, z_meas, ctx={"model": model})
    mean, cov, n_eff = mc_posterior(x5, p5, z_meas, model.covariance(),
                                    lambda s: s[:, 3:5].copy(), n_samples)
    err_mean = float(np.max(np.abs(mean - ref["x"])))
    err_state = float(np.max(np.abs(ekf.x[cols] - ref["x"])))
    rel_cov = frobenius_gap(cov, ref["p"])
    check("线性伪观测：蒙特卡洛后验 vs 卡尔曼单步（估计器也参与对照）",
          err_mean < 2e-3 and rel_cov < 0.02 and err_state < 1e-9,
          f"均值最大差 {err_mean:.3e}、估计器与参考最大差 {err_state:.3e}、"
          f"协方差 Frobenius 相对差 {rel_cov * 100:.2f}%、有效样本 {n_eff:.0f}/{n_samples}")

    # (b) 真实距离-方位观测：先验越大线性化误差越大，用它区分「代数错」与「线性化误差」
    print("    先验位姿标准差扫描（距离-方位观测，距离约 15 m）：")
    rows = []
    for sigma_pos in (0.05, 0.10, 0.20, 0.40):
        ekf = build_ekf(np.array([0.0, 0.0, 0.0]), [np.array([15.0, 2.0])])
        ekf.P[0:3, 0:3] += np.diag([sigma_pos ** 2, sigma_pos ** 2, np.deg2rad(2.0) ** 2])
        cols, x5, p5 = sub_state(ekf, 0)
        z_meas = np.array(h_lidar(x5), dtype=float)
        z_meas[0] += 0.06
        z_meas[1] = float(wrap_angle(z_meas[1] + 0.012))
        ref = independent_update(x5, p5, z_meas, R_LIDAR)
        mean, cov, n_eff = mc_posterior(x5, p5, z_meas, R_LIDAR, h_lidar_batch, n_samples)
        e_mean = float(np.max(np.abs(mean - ref["x"])))
        r_cov = frobenius_gap(cov, ref["p"])
        rows.append((sigma_pos, e_mean, r_cov, n_eff))
        print(f"      先验 σ={sigma_pos:.2f} m → 均值差 {e_mean:.3e}、协方差 Frobenius 相对差 {r_cov * 100:6.2f}%、"
              f"有效样本 {n_eff:.0f}")
    small_ok = rows[0][1] < 2e-3 and rows[0][2] < 0.02
    grows = rows[-1][1] > 3.0 * max(rows[0][1], 1e-6)
    check("弱非线性先验下估计器等于贝叶斯后验，且差距随先验增大而增长（判为线性化误差）",
          small_ok and grows,
          f"σ=0.05 均值差 {rows[0][1]:.3e} / 相对差 {rows[0][2] * 100:.2f}%；"
          f"σ=0.40 均值差 {rows[-1][1]:.3e}")


# ---------------------------------------------------------------- 用例三：跨 ±π
def case_wrap_across_pi() -> None:
    print("== 用例三：方位新息跨 ±π ==")
    lm = np.array([-10.0, 0.2])                 # 预测方位接近 +π
    ekf = build_ekf(np.array([0.0, 0.0, 0.0]), [lm])
    ekf.P[0:3, 0:3] += np.diag([0.3 ** 2, 0.3 ** 2, np.deg2rad(5.0) ** 2])
    cols, x5, p5 = sub_state(ekf, 0)

    pred_bearing = h_lidar(x5)[1]
    z_meas = np.array([h_lidar(x5)[0], float(wrap_angle(-np.pi + 0.05))], dtype=float)
    raw_diff = float(z_meas[1] - pred_bearing)          # 未折角：绝对值 > pi
    ref = independent_update(x5, p5, z_meas, R_LIDAR)
    model = LidarRangeBearing()
    nu_model = np.asarray(model.residual(z_meas, x5[0:3], x5[3:5], None), dtype=float)
    err_nu = float(np.max(np.abs(nu_model - ref["nu"])))
    check("折角后的方位新息 vs 平台 wrap_angle 口径",
          err_nu < 1e-12 and abs(nu_model[1]) < np.pi,
          f"未折角差 {raw_diff:.4f} rad、折角后 {float(nu_model[1]):.6f} rad、最大差 {err_nu:.3e}")

    d2 = ekf.update(0, z_meas)
    err_x = float(np.max(np.abs(ekf.x[cols] - ref["x"])))
    err_p = float(np.max(np.abs(ekf.P[np.ix_(cols, cols)] - ref["p"])))
    theta_ok = -np.pi < float(ekf.x[2]) <= np.pi
    check("跨 ±π 的单步更新一致且航向留在 (-π, π]",
          err_x < 1e-9 and err_p < 1e-9 and theta_ok,
          f"状态最大差 {err_x:.3e}、协方差最大差 {err_p:.3e}、NIS {d2:.6f}、theta {float(ekf.x[2]):.6f}")


def main() -> int:
    case_information_form()
    case_monte_carlo()
    case_wrap_across_pi()
    if FAILURES:
        print(f"\n[FAIL] 共 {len(FAILURES)} 项未通过：{FAILURES}")
        return 1
    print("\n[PASS] EKF 单步独立复核全部通过（信息形式、蒙特卡洛、跨 ±π）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
