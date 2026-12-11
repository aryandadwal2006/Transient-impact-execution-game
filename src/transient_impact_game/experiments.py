"""Deterministic synthetic experiments and CSV/JSON output."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .almgren_chriss import solve_almgren_chriss
from .game import player_costs, solve_execution_game
from .monte_carlo import simulate_realized_costs


def run_experiment(
    output_dir: str | Path = "results",
    n_steps: int = 24,
    n_paths: int = 20_000,
    seed: int = 7,
) -> dict:
    """Run a reproducible three-player synthetic execution experiment."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    parameters = {
        "inventories": [120.0, 85.0, 60.0],
        "temporary_impacts": [0.006, 0.008, 0.007],
        "risk_aversions": [0.08, 0.12, 0.05],
        "horizon": 1.0,
        "volatility": 0.025,
        "transient_amplitude": 0.0008,
        "decay_rate": 3.5,
        "permanent_impact": 0.00005,
    }

    result = solve_execution_game(
        inventories=parameters["inventories"],
        temporary_impacts=parameters["temporary_impacts"],
        risk_aversions=parameters["risk_aversions"],
        horizon=parameters["horizon"],
        n_steps=n_steps,
        volatility=parameters["volatility"],
        transient_amplitude=parameters["transient_amplitude"],
        decay_rate=parameters["decay_rate"],
        permanent_impact=parameters["permanent_impact"],
    )
    if not result.converged:
        raise RuntimeError(
            f"Execution-game solver did not converge: residual={result.projected_residual:.3e}"
        )

    baselines = []
    for player, inventory in enumerate(parameters["inventories"]):
        baseline = solve_almgren_chriss(
            total_inventory=inventory,
            horizon=parameters["horizon"],
            n_steps=n_steps,
            temporary_impact=parameters["temporary_impacts"][player],
            volatility=parameters["volatility"],
            risk_aversion=parameters["risk_aversions"][player],
            permanent_impact=parameters["permanent_impact"],
        )
        baselines.append(baseline.trades)

    costs = player_costs(
        result.schedules,
        parameters["inventories"],
        parameters["temporary_impacts"],
        parameters["risk_aversions"],
        parameters["horizon"],
        parameters["volatility"],
        result.impact_kernel,
    )
    monte_carlo = simulate_realized_costs(
        result.schedules,
        parameters["inventories"],
        parameters["temporary_impacts"],
        parameters["horizon"],
        parameters["volatility"],
        result.impact_kernel,
        n_paths=n_paths,
        seed=seed,
    )

    schedule_path = output / "schedules.csv"
    with schedule_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "player", "step", "time", "game_trade", "ac_baseline_trade",
                "game_inventory_after", "ac_inventory_after",
            ],
        )
        writer.writeheader()
        dt = parameters["horizon"] / n_steps
        for player in range(len(parameters["inventories"])):
            inventory_game = parameters["inventories"][player]
            inventory_ac = parameters["inventories"][player]
            for step in range(n_steps):
                inventory_game -= float(result.schedules[player, step])
                inventory_ac -= float(baselines[player][step])
                writer.writerow({
                    "player": player + 1,
                    "step": step,
                    "time": (step + 1) * dt,
                    "game_trade": result.schedules[player, step],
                    "ac_baseline_trade": baselines[player][step],
                    "game_inventory_after": inventory_game,
                    "ac_inventory_after": inventory_ac,
                })

    summary = {
        "model": "finite-horizon multi-player transient-impact liquidation game",
        "synthetic_only": True,
        "parameters": parameters,
        "n_steps": n_steps,
        "solver": {
            "converged": result.converged,
            "iterations": result.iterations,
            "projected_residual": result.projected_residual,
            "strong_convexity": result.strong_convexity,
            "gradient_lipschitz": result.gradient_lipschitz,
            "potential": result.potential,
        },
        "player_objective_values": costs.tolist(),
        "monte_carlo": monte_carlo,
        "baseline_l1_schedule_deviation": [
            float(np.sum(np.abs(result.schedules[i] - baselines[i])))
            for i in range(len(parameters["inventories"]))
        ],
        "outputs": ["summary.json", "schedules.csv"],
        "limitations": [
            "Synthetic model validation does not establish live-market profitability.",
            "The transient kernel is symmetric and exponential.",
            "Execution times are deterministic and trades are divisible.",
            "The model has no queue priority, stochastic liquidity replenishment or private information.",
        ],
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
