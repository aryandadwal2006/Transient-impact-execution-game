import numpy as np
import pytest

from transient_impact_game.kernels import exponential_impact_kernel, inventory_operator


def test_exponential_kernel_is_symmetric_and_positive_semidefinite():
    kernel = exponential_impact_kernel(
        n_steps=30, dt=0.1, decay_rate=2.4,
        transient_amplitude=0.7, permanent_impact=0.03,
    )
    assert np.allclose(kernel, kernel.T, atol=1e-14)
    assert np.linalg.eigvalsh(kernel).min() > -1e-10


def test_kernel_entries_match_definition():
    times = np.array([0.0, 0.5, 1.0])
    expected = 0.25 + 4.0 * np.exp(-2.0 * np.abs(times[:, None] - times[None, :]))
    kernel = exponential_impact_kernel(3, 0.5, 2.0, 4.0, 0.25)
    assert np.allclose(kernel, expected)


def test_inventory_operator_is_lower_triangular():
    operator = inventory_operator(4)
    assert np.array_equal(operator, np.tril(np.ones((4, 4))))
    assert np.array_equal(operator @ np.array([1.0, 2.0, 3.0, 4.0]),
                          np.array([1.0, 3.0, 6.0, 10.0]))


@pytest.mark.parametrize("kwargs", [
    {"n_steps": 0, "dt": 1.0, "decay_rate": 1.0},
    {"n_steps": 3, "dt": 0.0, "decay_rate": 1.0},
    {"n_steps": 3, "dt": 1.0, "decay_rate": 0.0},
    {"n_steps": 3, "dt": 1.0, "decay_rate": 1.0, "transient_amplitude": -1.0},
])
def test_invalid_kernel_inputs_raise(kwargs):
    with pytest.raises((TypeError, ValueError)):
        exponential_impact_kernel(**kwargs)
