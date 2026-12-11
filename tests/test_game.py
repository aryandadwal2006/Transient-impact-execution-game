import numpy as np
import pytest

from transient_impact_game.almgren_chriss import solve_almgren_chriss
from transient_impact_game.game import (
    build_game_quadratic,
    player_costs,
    project_simplex,
    solve_execution_game,
)


def _solve(**overrides):
    parameters = dict(
        inventories=[100.0, 80.0],
        temporary_impacts=[0.02, 0.025],
        risk_aversions=[0.2, 0.15],
        horizon=1.0,
        n_steps=16,
        volatility=0.03,
        transient_amplitude=0.0004,
        decay_rate=2.0,
        permanent_impact=0.00002,
    )
    parameters.update(overrides)
    return solve_execution_game(**parameters)


def test_projection_satisfies_simplex_constraints():
    values = np.array([-4.0, 2.0, 1.0, 8.0, -1.0])
    projected = project_simplex(values, 7.5)
    assert np.all(projected >= 0.0)
    assert np.isclose(np.sum(projected), 7.5, atol=1e-12)


def test_game_converges_and_respects_liquidation_constraints():
    result = _solve()
    assert result.converged
    assert result.projected_residual < 1e-8
    assert np.all(result.schedules >= -1e-10)
    assert np.allclose(np.sum(result.schedules, axis=1), [100.0, 80.0], atol=1e-8)
    assert np.allclose(result.inventory_after[:, -1], 0.0, atol=1e-8)


def test_symmetric_players_have_identical_schedules():
    result = _solve(
        inventories=[100.0, 100.0],
        temporary_impacts=[0.02, 0.02],
        risk_aversions=[0.2, 0.2],
    )
    assert result.converged
    assert np.allclose(result.schedules[0], result.schedules[1], atol=1e-8)


def test_zero_cross_impact_reduces_to_independent_almgren_chriss():
    parameters = dict(
        inventories=[100.0, 80.0],
        temporary_impacts=[0.02, 0.025],
        risk_aversions=[0.2, 0.15],
        horizon=1.0,
        n_steps=16,
        volatility=0.03,
        transient_amplitude=0.0,
        decay_rate=2.0,
        permanent_impact=0.0,
    )
    game = solve_execution_game(**parameters)
    assert game.converged
    for player in range(2):
        ac = solve_almgren_chriss(
            total_inventory=parameters["inventories"][player],
            horizon=parameters["horizon"],
            n_steps=parameters["n_steps"],
            temporary_impact=parameters["temporary_impacts"][player],
            volatility=parameters["volatility"],
            risk_aversion=parameters["risk_aversions"][player],
        )
        assert np.allclose(game.schedules[player], ac.trades, atol=1e-7)


def test_potential_hessian_is_symmetric_positive_definite():
    hessian, linear, _ = build_game_quadratic(
        inventories=[100.0, 80.0, 60.0],
        temporary_impacts=[0.02, 0.025, 0.03],
        risk_aversions=[0.2, 0.15, 0.1],
        horizon=1.0,
        n_steps=12,
        volatility=0.03,
        transient_amplitude=0.001,
        decay_rate=2.0,
    )
    assert np.allclose(hessian, hessian.T, atol=1e-12)
    assert np.linalg.eigvalsh(hessian).min() > 0.0
    assert np.all(np.isfinite(linear))


def test_player_costs_are_finite_and_positive():
    result = _solve()
    costs = player_costs(
        result.schedules, [100.0, 80.0], [0.02, 0.025], [0.2, 0.15],
        1.0, 0.03, result.impact_kernel,
    )
    assert np.all(np.isfinite(costs))
    assert np.all(costs > 0.0)


def test_invalid_game_inputs_fail_explicitly():
    with pytest.raises(ValueError):
        _solve(inventories=[100.0])
    with pytest.raises(ValueError):
        _solve(temporary_impacts=[0.02])
    with pytest.raises(ValueError):
        _solve(risk_aversions=[0.2, -0.1])
