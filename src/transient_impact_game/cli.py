"""Command-line entry point."""

from __future__ import annotations

import argparse
import json

from .experiments import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the synthetic transient-impact execution-game experiment."
    )
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--steps", type=int, default=24, help="Number of execution intervals")
    parser.add_argument("--paths", type=int, default=20_000, help="Monte Carlo paths")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    args = parser.parse_args()

    summary = run_experiment(
        output_dir=args.output,
        n_steps=args.steps,
        n_paths=args.paths,
        seed=args.seed,
    )
    print(json.dumps({
        "solver": summary["solver"],
        "player_objective_values": summary["player_objective_values"],
        "outputs": summary["outputs"],
    }, indent=2))


if __name__ == "__main__":
    main()
