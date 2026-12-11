"""Impact kernels and inventory operators."""

from __future__ import annotations

import numpy as np

from .validation import nonnegative_scalar, positive_int, positive_scalar


def exponential_impact_kernel(
    n_steps: int,
    dt: float,
    decay_rate: float,
    transient_amplitude: float = 1.0,
    permanent_impact: float = 0.0,
) -> np.ndarray:
    """Return K[k,l] = permanent + amplitude * exp(-rho * |t_k-t_l|).

    The exponential covariance kernel is positive semidefinite for rho > 0
    on an equally spaced time grid. The permanent component is rank one and
    positive semidefinite when its coefficient is nonnegative.
    """
    n_steps = positive_int(n_steps, "n_steps")
    dt = positive_scalar(dt, "dt")
    decay_rate = positive_scalar(decay_rate, "decay_rate")
    transient_amplitude = nonnegative_scalar(transient_amplitude, "transient_amplitude")
    permanent_impact = nonnegative_scalar(permanent_impact, "permanent_impact")

    times = np.arange(n_steps, dtype=float) * dt
    distance = np.abs(times[:, None] - times[None, :])
    kernel = permanent_impact + transient_amplitude * np.exp(-decay_rate * distance)
    return 0.5 * (kernel + kernel.T)


def inventory_operator(n_steps: int) -> np.ndarray:
    """Map interval executions to inventory remaining after each execution."""
    n_steps = positive_int(n_steps, "n_steps")
    return np.tril(np.ones((n_steps, n_steps), dtype=float))
