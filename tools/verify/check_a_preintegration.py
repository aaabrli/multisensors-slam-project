"""A 线的预积分交叉复核（docs/02 §6 的 “预积分常值角速度” 一行）。

复核 C 的 `track_vio.preintegration.preintegrate`：在常值角速度、常值机体系比力下，
它的中点积分应收敛到解析解，且步长减半时误差按二阶下降。

用法（仓库根目录）：
  py -3 -B tools/verify/check_a_preintegration.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from track_vio.event_buffer import ImuSample  # noqa: E402
from track_vio.preintegration import preintegrate, rotation2  # noqa: E402

OMEGA = 0.5          # rad/s，常值角速度
ACCEL = np.array([0.30, -0.10])   # m/s²，常值机体系比力
G = 9.81
J = np.array([[0.0, -1.0], [1.0, 0.0]])


def analytic(omega, accel, total_t):
    """常值 ω 与常值机体系比力 a 下的解析预积分（在起始机体系表达）。

    因为 d/dt[R(ωt)J] = −ω R(ωt)，可得
      delta_v = ∫₀ᵀ R(ωt) a dt            = (I − R(ωT)) J a / ω
      delta_p = ∫₀ᵀ delta_v(t) dt          = (I − R(ωT)) a / ω² + (T/ω) J a
    """
    R = rotation2(omega * total_t)
    eye = np.eye(2)
    if abs(omega) < 1e-12:
        return 0.5 * accel * total_t**2, accel * total_t, 0.0
    dv = (eye - R) @ (J @ accel) / omega
    dp = (eye - R) @ accel / omega**2 + (total_t / omega) * (J @ accel)
    return dp, dv, omega * total_t


def reference_rk4(total_t, dt=1e-5):
    """独立的四阶龙格库塔积分（不依赖 C 的中点格式），作为第二把尺子。"""
    n = int(round(total_t / dt))
    dp = np.zeros(2)
    dv = np.zeros(2)
    th = 0.0

    def f(th_, dv_):
        return dv_, rotation2(th_) @ ACCEL

    for _ in range(n):
        k1p, k1v = f(th, dv)
        k2p, k2v = f(th + 0.5 * dt * OMEGA, dv + 0.5 * dt * k1v)
        k3p, k3v = f(th + 0.5 * dt * OMEGA, dv + 0.5 * dt * k2v)
        k4p, k4v = f(th + dt * OMEGA, dv + dt * k3v)
        dp = dp + dt / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p)
        dv = dv + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        th = th + dt * OMEGA
    return dp, dv, th


def reference_integral(total_t, n=400000):
    """独立的高密度中点积分（n 足够大时收敛到真值），用来验证解析式本身。"""
    dt = total_t / n
    dp = np.zeros(2)
    dv = np.zeros(2)
    th = 0.0
    for _ in range(n):
        th_mid = th + 0.5 * OMEGA * dt
        a_world = rotation2(th_mid) @ ACCEL
        dp = dp + dv * dt + 0.5 * a_world * dt * dt
        dv = dv + a_world * dt
        th = th + OMEGA * dt
    return dp, dv, th


def make_samples(total_t, dt):
    times = np.arange(dt, total_t + 0.5 * dt, dt)
    return [ImuSample(t=float(t), gyro=np.array([0.0, 0.0, OMEGA]),
                      accel=np.array([ACCEL[0], ACCEL[1], G])) for t in times]


def main():
    total_t = 1.0
    dp_ref, dv_ref, th_ref = analytic(OMEGA, ACCEL, total_t)
    print(f"解析解：delta_p={dp_ref} delta_v={dv_ref} delta_theta={th_ref:.9f}")

    fdp, fdv, fth = reference_integral(total_t)
    g1 = max(np.max(np.abs(fdp - dp_ref)), np.max(np.abs(fdv - dv_ref)))
    rdp, rdv, rth = reference_rk4(total_t)
    g2 = max(np.max(np.abs(rdp - dp_ref)), np.max(np.abs(rdv - dv_ref)))
    ok_formula = g1 < 1e-9 and g2 < 1e-9
    print(f"[{'PASS' if ok_formula else 'FAIL'}] 解析式自检（{400000} 步中点积分差 "
          f"{g1:.3e}；dt=1e-5 的 RK4 差 {g2:.3e}）")

    errs = {}
    for dt in (0.01, 0.005, 0.0025):
        res = preintegrate(make_samples(total_t, dt), start_time=0.0, end_time=total_t)
        err_p = float(np.max(np.abs(res.delta_p - dp_ref)))
        err_v = float(np.max(np.abs(res.delta_v - dv_ref)))
        err_th = float(abs(res.delta_theta - th_ref))
        errs[dt] = max(err_p, err_v, err_th)
        print(f"  dt={dt:.4f}  误差 p={err_p:.3e} v={err_v:.3e} theta={err_th:.3e}"
              f"  样本数={res.n_samples}")

    ok_small = errs[0.01] < 1e-4
    ok_order = errs[0.01] / max(errs[0.005], 1e-18) > 3.5 and errs[0.005] / max(errs[0.0025], 1e-18) > 3.5
    print(f"[{'PASS' if ok_small else 'FAIL'}] 100 Hz 误差 < 1e-4（{errs[0.01]:.3e}）")
    print(f"[{'PASS' if ok_order else 'FAIL'}] 二阶收敛：误差比 "
          f"{errs[0.01]/errs[0.005]:.2f}× / {errs[0.005]/errs[0.0025]:.2f}×（阈值 3.5×）")
    return 0 if (ok_formula and ok_small and ok_order) else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
