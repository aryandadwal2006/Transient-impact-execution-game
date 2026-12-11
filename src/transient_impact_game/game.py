"""Finite-horizon transient-impact execution game."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernels import exponential_impact_kernel, inventory_operator
from .validation import (
    nonnegative_scalar,
    parameter_vector,
    positive_int,
    positive_scalar,
)


@dataclass(frozen=True)
class ExecutionGameResult:
    schedules: np.ndarray
    inventory_after: np.ndarray
    potential: float
    iterations: int
    projected_residual: float
    converged: bool
    strong_convexity: float
    gradient_lipschitz: float
    impact_kernel: np.ndarray


def project_simplex(values: np.ndarray, total: float) -> np.ndarray:
    """Euclidean projection onto {x >= 0, sum(x) = total}."""
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("values must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(vector)):
        raise ValueError("values must be finite")
    total = nonnegative_scalar(total, "total")
    if total == 0.0:
        return np.zeros_like(vector)

    ordered = np.sort(vector)[::-1]
    cumulative = np.cumsum(ordered) - total
    indices = np.arange(1, vector.size + 1, dtype=float)
    admissible = ordered - cumulative / indices > 0.0
    rho = int(np.flatnonzero(admissible)[-1])
    threshold = cumulative[rho] / float(rho + 1)
    projected = np.maximum(vector - threshold, 0.0)

    error = total - float(np.sum(projected))
    projected[int(np.argmax(projected))] += error
    return projected


def _validate_game_inputs(
    inventories,
    temporary_impacts,
    risk_aversions,
    horizon,
    n_steps,
    volatility,
    transient_amplitude,
    decay_rate,
    permanent_impact,
):
    inv = np.asarray(inventories, dtype=float)
    if inv.ndim != 1 or inv.size < 2:
        raise ValueError("inventories must contain at least two players")
    if not np.all(np.isfinite(inv)) or np.any(inv <= 0.0):
        raise ValueError("inventories must be finite and strictly positive")

    n_players = inv.size
    temp = parameter_vector(
        temporary_impacts, "temporary_impacts", n_players, strictly_positive=True
    )
    risk = parameter_vector(
        risk_aversions, "risk_aversions", n_players, strictly_positive=False
    )
    horizon = positive_scalar(horizon, "horizon")
    n_steps = positive_int(n_steps, "n_steps")
    volatility = nonnegative_scalar(volatility, "volatility")
    transient_amplitude = nonnegative_scalar(transient_amplitude, "transient_amplitude")
    decay_rate = positive_scalar(decay_rate, "decay_rate")
    permanent_impact = nonnegative_scalar(permanent_impact, "permanent_impact")
    return inv, temp, risk, horizon, n_steps, volatility, transient_amplitude, decay_rate, permanent_impact


def build_game_quadratic(
    inventories,
    temporary_impacts,
    risk_aversions,
    horizon: float,
    n_steps: int,
    volatility: float,
    transient_amplitude: float,
    decay_rate: float,
    permanent_impact: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the symmetric potential Hessian A, linear term b and kernel K.

    Flattening order is player-major: [q_1, q_2, ..., q_M]. The gradient
    A @ q + b equals the vector of each player's objective gradient.
    """
    inv = np.asarray(inventories, dtype=float)
    if inv.ndim != 1 or inv.size < 2:
        raise ValueError("inventories must contain at least two players")

    inv, temp, risk, horizon, n_steps, volatility, transient_amplitude, decay_rate, permanent_impact = (
        _validate_game_inputs(
            inv, temporary_impacts, risk_aversions, horizon, n_steps,
            volatility, transient_amplitude, decay_rate, permanent_impact
        )
    )
    n_players = inv.size
    dt = horizon / n_steps
    kernel = exponential_impact_kernel(
        n_steps, dt, decay_rate, transient_amplitude, permanent_impact
    )
    lower = inventory_operator(n_steps)
    identity = np.eye(n_steps)
    ones = np.ones(n_steps)
    hessian = np.zeros((n_players * n_steps, n_players * n_steps), dtype=float)
    linear = np.zeros(n_players * n_steps, dtype=float)

    for player in range(n_players):
        block = slice(player * n_steps, (player + 1) * n_steps)
        risk_scale = risk[player] * volatility**2 * dt
        diagonal = (
            kernel
            + temp[player] / dt * identity
            + risk_scale * (lower.T @ lower)
        )
        hessian[block, block] = diagonal
        linear[block] = -risk_scale * inv[player] * (lower.T @ ones)

        for other in range(n_players):
            if other != player:
                other_block = slice(other * n_steps, (other + 1) * n_steps)
                hessian[block, other_block] = kernel

    return hessian, linear, kernel


def _project_profile(profile: np.ndarray, inventories: np.ndarray, n_steps: int) -> np.ndarray:
    projected = np.empty_like(profile)
    for player, inventory in enumerate(inventories):
        block = slice(player * n_steps, (player + 1) * n_steps)
        projected[block] = project_simplex(profile[block], float(inventory))
    return projected


def solve_execution_game(
    inventories,
    temporary_impacts,
    risk_aversions,
    horizon: float,
    n_steps: int,
    volatility: float,
    transient_amplitude: float,
    decay_rate: float,
    permanent_impact: float = 0.0,
    tolerance: float = 1e-10,
    max_iterations: int = 100_000,
) -> ExecutionGameResult:
    """Compute the unique Nash equilibrium of the convex potential game.

    A result with converged=False must not be treated as an equilibrium.
    """
    inv, temp, risk, horizon, n_steps, volatility, transient_amplitude, decay_rate, permanent_impact = (
        _validate_game_inputs(
            inventories, temporary_impacts, risk_aversions, horizon, n_steps,
            volatility, transient_amplitude, decay_rate, permanent_impact
        )
    )
    tolerance = positive_scalar(tolerance, "tolerance")
    max_iterations = positive_int(max_iterations, "max_iterations")
    hessian, linear, kernel = build_game_quadratic(
        inv, temp, risk, horizon, n_steps, volatility,
        transient_amplitude, decay_rate, permanent_impact
    )

    eigenvalues = np.linalg.eigvalsh(hessian)
    strong_convexity = float(eigenvalues[0])
    lipschitz = float(eigenvalues[-1])
    if strong_convexity <= 0.0:
        raise ArithmeticError("Potential Hessian is not positive definite")

    step = 2.0 / (lipschitz + strong_convexity)
    profile = np.concatenate([
        np.full(n_steps, inventory / n_steps, dtype=float) for inventory in inv
    ])
    scale = max(1.0, float(np.max(inv)))
    residual = np.inf
    converged = False

    for iteration in range(1, max_iterations + 1):
        gradient = hessian @ profile + linear
        profile = _project_profile(profile - step * gradient, inv, n_steps)
        fixed_point = _project_profile(
            profile - step * (hessian @ profile + linear), inv, n_steps
        )
        residual = float(np.linalg.norm(fixed_point - profile, ord=np.inf))
        if residual <= tolerance * scale:
            converged = True
            break

    if not converged:
        iteration = max_iterations

    schedules = profile.reshape(inv.size, n_steps)
    lower = inventory_operator(n_steps)
    inventory_after = np.vstack([
        inv[player] - lower @ schedules[player]
        for player in range(inv.size)
    ])
    potential = float(0.5 * profile @ hessian @ profile + linear @ profile)

    return ExecutionGameResult(
        schedules=schedules,
        inventory_after=inventory_after,
        potential=potential,
        iterations=iteration,
        projected_residual=residual,
        converged=converged,
        strong_convexity=strong_convexity,
        gradient_lipschitz=lipschitz,
        impact_kernel=kernel,
    )


def player_costs(
    schedules: np.ndarray,
    inventories,
    temporary_impacts,
    risk_aversions,
    horizon: float,
    volatility: float,
    impact_kernel: np.ndarray,
) -> np.ndarray:
    """Evaluate each player's objective, excluding constants independent of its schedule."""
    q = np.asarray(schedules, dtype=float)
    inv = np.asarray(inventories, dtype=float)
    if q.ndim != 2:
        raise ValueError("schedules must have shape (players, steps)")
    n_players, n_steps = q.shape
    temp = parameter_vector(temporary_impacts, "temporary_impacts", n_players, strictly_positive=True)
    risk = parameter_vector(risk_aversions, "risk_aversions", n_players, strictly_positive=False)
    kernel = np.asarray(impact_kernel, dtype=float)
    if kernel.shape != (n_steps, n_steps):
        raise ValueError("impact_kernel has an incompatible shape")
    if inv.shape != (n_players,):
        raise ValueError("inventories has an incompatible shape")

    dt = positive_scalar(horizon, "horizon") / n_steps
    volatility = nonnegative_scalar(volatility, "volatility")
    lower = inventory_operator(n_steps)
    totals = np.sum(q, axis=0)
    costs = np.empty(n_players, dtype=float)

    for player in range(n_players):
        own = q[player]
        others = totals - own
        remaining = inv[player] - lower @ own
        transient = 0.5 * float(own @ kernel @ own) + float(own @ kernel @ others)
        temporary = temp[player] / (2.0 * dt) * float(own @ own)
        risk_cost = 0.5 * risk[player] * volatility**2 * dt * float(remaining @ remaining)
        costs[player] = transient + temporary + risk_cost
    return costs
