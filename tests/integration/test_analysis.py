from pathlib import Path

from samabench import run_experiment
from samabench.analysis import read_runs
from tests.helpers import example


def test_files_of_a_real_run_can_be_read(tmp_path: Path) -> None:
    summary = run_experiment(example("sphere_ga_ib_rbf", tmp_path / "run"))
    found = read_runs(tmp_path)
    assert found.unusable == ()
    (run,) = found.runs
    assert (run.seed, run.budget) == (summary.seed, summary.evaluation_budget)
    assert len(run.objectives) == summary.objective_evaluations
    assert run.best_objectives[-1] == summary.best_objective
    assert run.setup.surrogate.parameters["provenance.model_id"] == "cubic"
    assert {"samabench", "numpy", "scipy"} <= set(run.versions)
