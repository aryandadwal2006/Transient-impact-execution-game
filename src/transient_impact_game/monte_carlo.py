"""Monte Carlo checks for Brownian execution risk."""

from __future__ import annotations

import numpy as np

from .kernels import inventory_operator
from .validation import nonnegative_scalar, positive_int, positive_scalar


def simulate_realized_costs(
    schedules: np.ndarray,
    inventories,
    temporary_impacts,
    horizon: float,
    volatility: float,
    impact_kernel: np.ndarray,
    n_paths: int = 20_000,
    seed: int = 7,
) -> dict:
    """Simulate execution costs under common Brownian price risk.

    Post-execution inventory in interval k is exposed to the next Brownian
    increment. For player i, the random risk component is

        -sigma * sqrt(dt) * sum_k x_i[k] * Z[k],

    so its variance is exactly sigma**2 * dt * sum_k x_i[k]**2.
    """
    q = np.asarray(schedules, dtype=float)
    inv = np.asarray(inventories, dtype=float)
    if q.ndim != 2:
        raise ValueError("schedules must have shape (players, steps)")
    n_players, n_steps = q.shape
    if inv.shape != (n_players,) or not np.all(np.isfinite(inv)):
        raise ValueError("inventories has an incompatible shape")
    if not np.all(np.isfinite(q)):
        raise ValueError("schedules must be finite")
    if np.any(q < -1e-10):
        raise ValueError("schedules must be nonnegative")
    if not np.allclose(np.sum(q, axis=1), inv, atol=1e-8, rtol=1e-10):
        raise ValueError("each schedule must liquidate its specified inventory")

    temp = np.asarray(temporary_impacts, dtype=float)
    if temp.shape != (n_players,) or np.any(temp <= 0.0) or not np.all(np.isfinite(temp)):
        raise ValueError("temporary_impacts must be finite, positive and player-sized")
    horizon = positive_scalar(horizon, "horizon")
    volatility = nonnegative_scalar(volatility, "volatility")
    n_paths = positive_int(n_paths, "n_paths")
    seed = int(seed)
    kernel = np.asarray(impact_kernel, dtype=float)
    if kernel.shape != (n_steps, n_steps) or not np.all(np.isfinite(kernel)):
        raise ValueError("impact_kernel has an incompatible shape")

    dt = horizon / n_steps
    lower = inventory_operator(n_steps)
    remaining = np.vstack([inv[i] - lower @ q[i] for i in range(n_players)])
    total_flow = np.sum(q, axis=0)
    deterministic_cost = np.empty(n_players, dtype=float)
    theoretical_std = volatility * np.sqrt(dt * np.sum(remaining**2, axis=1))

    for player in range(n_players):
        own = q[player]
        others = total_flow - own
        deterministic_cost[player] = (
            0.5 * float(own @ kernel @ own)
            + float(own @ kernel @ others)
            + temp[player] / (2.0 * dt) * float(own @ own)
        )

    rng = np.random.default_rng(seed)
    innovations = rng.standard_normal((n_paths, n_steps))
    noise_cost = -volatility * np.sqrt(dt) * (innovations @ remaining.T)

    report = {}
    for player in range(n_players):
        realized = deterministic_cost[player] + noise_cost[:, player]
        report[f"player_{player + 1}"] = {
            "deterministic_cost": float(deterministic_cost[player]),
            "sample_mean": float(np.mean(realized)),
            "sample_std": float(np.std(realized, ddof=1)),
            "theoretical_std": float(theoretical_std[player]),
            "paths": n_paths,
        }
    return report
