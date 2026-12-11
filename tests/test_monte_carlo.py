import numpy as np

from transient_impact_game.game import solve_execution_game
from transient_impact_game.monte_carlo import simulate_realized_costs


def test_monte_carlo_risk_standard_deviation_matches_theory():
    result = solve_execution_game(
        inventories=[100.0, 80.0],
        temporary_impacts=[0.02, 0.025],
        risk_aversions=[0.2, 0.15],
        horizon=1.0,
        n_steps=12,
        volatility=0.03,
        transient_amplitude=0.0004,
        decay_rate=2.0,
    )
    report = simulate_realized_costs(
        result.schedules, [100.0, 80.0], [0.02, 0.025],
        1.0, 0.03, result.impact_kernel, n_paths=100_000, seed=123,
    )
    for player in ("player_1", "player_2"):
        empirical = report[player]["sample_std"]
        theoretical = report[player]["theoretical_std"]
        assert abs(empirical - theoretical) / theoretical < 0.02
        assert abs(report[player]["sample_mean"] -
                   report[player]["deterministic_cost"]) < 0.02 * theoretical


def test_monte_carlo_is_reproducible():
    result = solve_execution_game(
        [50.0, 40.0], [0.02, 0.03], [0.1, 0.2],
        1.0, 8, 0.02, 0.0003, 2.0,
    )
    args = (
        result.schedules, [50.0, 40.0], [0.02, 0.03], 1.0, 0.02,
        result.impact_kernel,
    )
    first = simulate_realized_costs(*args, n_paths=2000, seed=11)
    second = simulate_realized_costs(*args, n_paths=2000, seed=11)
    assert first == second
