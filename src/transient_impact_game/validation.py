"""Input validation shared by the numerical routines."""

from __future__ import annotations

import numpy as np


def positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


def finite_scalar(value: float, name: str) -> float:
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def nonnegative_scalar(value: float, name: str) -> float:
    result = finite_scalar(value, name)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def positive_scalar(value: float, name: str) -> float:
    result = finite_scalar(value, name)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def parameter_vector(values, name: str, length: int, *, strictly_positive: bool) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.shape != (length,):
        raise ValueError(f"{name} must have shape ({length},)")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    if strictly_positive and np.any(vector <= 0.0):
        raise ValueError(f"{name} must contain only positive values")
    if not strictly_positive and np.any(vector < 0.0):
        raise ValueError(f"{name} must contain only nonnegative values")
    return vector.copy()
