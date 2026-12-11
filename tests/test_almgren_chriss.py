import numpy as np

from transient_impact_game.almgren_chriss import solve_almgren_chriss


def test_zero_risk_aversion_gives_uniform_execution():
    result = solve_almgren_chriss(
        total_inventory=120.0, horizon=1.0, n_steps=12,
        temporary_impact=0.03, volatility=0.02, risk_aversion=0.0,
    )
    assert np.allclose(result.trades, 10.0, atol=1e-11)
    assert np.isclose(np.sum(result.trades), 120.0)
    assert result.kkt_residual < 1e-9


def test_positive_risk_aversion_front_loads_execution():
    patient = solve_almgren_chriss(
        total_inventory=100.0, horizon=1.0, n_steps=20,
        temporary_impact=0.02, volatility=0.03, risk_aversion=0.0,
    )
    urgent = solve_almgren_chriss(
        total_inventory=100.0, horizon=1.0, n_steps=20,
        temporary_impact=0.02, volatility=0.03, risk_aversion=2.0,
    )
    assert urgent.trades[0] > urgent.trades[-1]
    assert urgent.trades[0] > patient.trades[0]
    assert np.all(urgent.trades >= 0.0)
    assert np.isclose(np.sum(urgent.trades), 100.0, atol=1e-10)


def test_kkt_solution_has_small_stationarity_residual():
    result = solve_almgren_chriss(
        total_inventory=75.0, horizon=2.0, n_steps=16,
        temporary_impact=0.015, volatility=0.2, risk_aversion=0.4,
    )
    assert result.kkt_residual < 1e-9
    assert np.min(result.inventory_after) >= -1e-9
    assert abs(result.inventory_after[-1]) < 1e-9
