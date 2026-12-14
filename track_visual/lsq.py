"""可复用的 NumPy 非线性最小二乘，不依赖相机或仿真数据。"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class SolveReport:
    iters: int
    chi2_before: float
    chi2_after: float
    converged: bool
    time_s: float
    lambda_used: float | None


def _solve_normal(H, rhs, split):
    if split is None or not 0 < split < len(rhs):
        return np.linalg.solve(H, rhs)
    # Schur 消去后半部分（地图点），再回代。
    A, B, C = H[:split, :split], H[:split, split:], H[split:, split:]
    terms = np.linalg.solve(C, np.column_stack((B.T, rhs[split:])))
    x = np.linalg.solve(A - B @ terms[:, :-1], rhs[:split] - B @ terms[:, -1])
    return np.r_[x, terms[:, -1] - terms[:, :-1] @ x]


def least_squares(linearize, initial, *, method="lm", iters=15, split=None, tolerance=1e-7,
                  retract=None):
    """求 min ||r||²。linearize(x) 返回已白化的 r,J；retract 可自定义状态更新。"""
    if method not in ("gn", "lm") or iters < 1:
        raise ValueError("求解方式须为 gn 或 lm，迭代次数须为正")
    started = perf_counter()
    x = np.array(initial, dtype=float, copy=True)
    residual, jacobian = linearize(x)
    before = cost = float(residual @ residual)
    if not np.isfinite(cost) or not np.all(np.isfinite(jacobian)):
        raise ValueError("初始残差或雅可比无效")
    damp = 1e-3
    converged = False
    for iteration in range(1, iters + 1):
        gradient = jacobian.T @ residual
        if not len(gradient) or np.linalg.norm(gradient, np.inf) < tolerance:
            converged = True
            break
        H = jacobian.T @ jacobian
        scale = np.maximum(np.diag(H), 1.0)
        for retry in range(10):
            try:
                matrix = H + np.diag(scale * damp) if method == "lm" else H
                step = _solve_normal(matrix, -gradient, split)
            except np.linalg.LinAlgError:
                if method == "gn":
                    step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
                else:
                    damp *= 5
                    continue
            if method == "gn":
                step *= 0.5 ** retry
            candidate = x + step if retract is None else retract(x.copy(), step)
            new_r, new_J = linearize(candidate)
            new_cost = float(new_r @ new_r)
            if np.isfinite(new_cost) and new_cost <= cost and np.all(np.isfinite(new_J)):
                converged = (np.linalg.norm(step) < tolerance or cost - new_cost <= tolerance * (1 + cost))
                x, residual, jacobian, cost = candidate, new_r, new_J, new_cost
                damp = max(1e-10, damp / 3)
                break
            if method == "lm":
                damp *= 5
        else:
            break
        if converged:
            break
    return x, SolveReport(iteration, before, cost, converged, perf_counter() - started,
                          damp if method == "lm" else None)
