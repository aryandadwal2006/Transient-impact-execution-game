import json

from transient_impact_game.experiments import run_experiment


def test_experiment_writes_reproducible_artifacts(tmp_path):
    summary = run_experiment(tmp_path, n_steps=8, n_paths=2000, seed=9)
    summary_path = tmp_path / "summary.json"
    schedules_path = tmp_path / "schedules.csv"

    assert summary_path.is_file()
    assert schedules_path.is_file()
    loaded = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded["synthetic_only"] is True
    assert loaded["solver"]["converged"] is True
    assert len(loaded["player_objective_values"]) == 3
    assert len(schedules_path.read_text(encoding="utf-8").splitlines()) == 25
