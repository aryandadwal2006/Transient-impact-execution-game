"""Discrete Almgren-Chriss benchmark solved through its KKT system."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import inventory_operator
from .validation import nonnegative_scalar, positive_int, positive_scalar


@dataclass(frozen=True)
class AlmgrenChrissResult:
    trades: np.ndarray
    inventory_after: np.ndarray
    objective: float
    kkt_residual: float
    lagrange_multiplier: float


def solve_almgren_chriss(
    total_inventory: float,
    horizon: float,
    n_steps: int,
    temporary_impact: float,
    volatility: float,
    risk_aversion: float,
    permanent_impact: float = 0.0,
) -> AlmgrenChrissResult:
    """Solve a discrete mean-variance liquidation problem.

    Minimize
        eta / dt * sum(q[k]**2)
        + risk_aversion * sigma**2 * dt * sum(x[k]**2)
        + 0.5 * permanent_impact * X**2

    subject to sum(q) = X, where x is inventory immediately after each
    execution. The permanent-impact term is constant for a fixed total
    inventory and therefore does not change the optimal schedule.

    The equality-constrained quadratic problem is solved directly through
    its KKT system. No optimizer package is required.
    """
    total_inventory = positive_scalar(total_inventory, "total_inventory")
    horizon = positive_scalar(horizon, "horizon")
    n_steps = positive_int(n_steps, "n_steps")
    temporary_impact = positive_scalar(temporary_impact, "temporary_impact")
    volatility = nonnegative_scalar(volatility, "volatility")
    risk_aversion = nonnegative_scalar(risk_aversion, "risk_aversion")
    permanent_impact = nonnegative_scalar(permanent_impact, "permanent_impact")

    dt = horizon / n_steps
    identity = np.eye(n_steps)
    ones = np.ones(n_steps)
    lower = inventory_operator(n_steps)

    risk_scale = risk_aversion * volatility**2 * dt
    hessian = (
        2.0 * temporary_impact / dt * identity
        + 2.0 * risk_scale * (lower.T @ lower)
    )
    linear = -2.0 * risk_scale * total_inventory * (lower.T @ ones)

    kkt = np.zeros((n_steps + 1, n_steps + 1), dtype=float)
    kkt[:n_steps, :n_steps] = hessian
    kkt[:n_steps, n_steps] = ones
    kkt[n_steps, :n_steps] = ones
    rhs = np.concatenate((-linear, [total_inventory]))

    solution = np.linalg.solve(kkt, rhs)
    trades = solution[:n_steps].copy()
    multiplier = float(solution[n_steps])
    inventory_after = total_inventory - lower @ trades

    if np.min(trades) < -1e-9:
        raise ArithmeticError("The unconstrained KKT solution contains negative executions")
    trades[np.abs(trades) < 1e-13] = 0.0
    residual_vector = hessian @ trades + linear + multiplier * ones
    kkt_residual = float(max(
        np.linalg.norm(residual_vector, ord=np.inf),
        abs(np.sum(trades) - total_inventory),
    ))

    objective = (
        temporary_impact / dt * float(trades @ trades)
        + risk_scale * float(inventory_after @ inventory_after)
        + 0.5 * permanent_impact * total_inventory**2
    )

    return AlmgrenChrissResult(
        trades=trades,
        inventory_after=inventory_after,
        objective=float(objective),
        kkt_residual=kkt_residual,
        lagrange_multiplier=multiplier,
    )
