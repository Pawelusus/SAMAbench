import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

from samabench import RunSummary, cli, run_experiment
from samabench.core.constants import ObjectiveDirection
from samabench.core.run_writer import SurrogateFits
from samabench.errors import ConfigurationError, IssueCode
from samabench.surrogates.rbf import RBF
from tests.doubles import FunctionProblem
from tests.helpers import config, example, make_runner


def run_example(
    folder: Path, name: str = "sphere_random_search", **sections: Any
) -> RunSummary:
    """Run an example config in a folder, with some sections replaced."""
    return run_experiment(example(name, folder / "out") | sections)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def lines(path: Path) -> list[Any]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def measurements(out: Path) -> list[Any]:
    return lines(out / "evaluations.jsonl")


@pytest.mark.parametrize(
    "name,optimizer",
    [
        ("sphere_random_search", "random_search"),
        ("sphere_ga_baseline", "genetic_algorithm"),
    ],
)
def test_baseline_run_uses_its_budget_and_reports_its_results(
    tmp_path: Path, name: str, optimizer: str
) -> None:
    summary = run_example(tmp_path / "run", name)
    out = tmp_path / "run" / "out"
    records = measurements(out)
    iterations = [record["iteration"] for record in records]
    assert iterations == [1] * 20 + [i for i in range(2, 10) for _ in range(10)]
    assert sorted(path.name for path in out.iterdir()) == [
        "evaluations.jsonl",
        "final.json",
        "provenance.json",
        "resolved-config.json",
        "snapshots",
    ]
    assert sorted(path.name for path in (out / "snapshots").iterdir()) == [
        f"snapshot-{iteration:06d}.json" for iteration in (2, 4, 6, 8)
    ]
    final = read(out / "final.json")
    assert final["experiment"] == {
        "name": name,
        "seed": 12345,
        "objective_direction": "minimize",
        "problem": "sphere",
        "space": "continuous_space",
        "initial_design": "latin_hypercube",
        "optimizer": optimizer,
        "strategy": "baseline",
        "surrogate": None,
        "training_strategy": None,
        "archive_management": None,
    }
    best = min(records, key=lambda record: record["objective"])
    assert final["progress"]["completed_iterations"] == 9
    assert final["progress"]["objective_evaluations"] == 100
    assert final["progress"]["best_measured"]["evaluation_id"] == best["evaluation_id"]
    assert summary == RunSummary(
        output_dir=str(out),
        seed=12345,
        completed_iterations=9,
        objective_evaluations=100,
        evaluation_budget=100,
        best_evaluation_id=best["evaluation_id"],
        best_objective=best["objective"],
        best_candidate=tuple(best["candidate"]),
        surrogate_fits=None,
    )


def test_surrogate_run_evaluates_only_some_of_the_candidates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_example(tmp_path / "baseline", "sphere_ga_baseline")
    summary = run_example(tmp_path / "surrogate", "sphere_ga_ib_rbf")
    out = tmp_path / "surrogate" / "out"
    records, final = measurements(out), read(out / "final.json")
    assert records[:20] == measurements(tmp_path / "baseline" / "out")[:20]
    # Of 10 candidates in each of the 16 later iterations, 5 are evaluated.
    assert [r["iteration"] for r in records[20:]] == [
        i for i in range(2, 18) for _ in range(5)
    ]
    assert final["progress"]["objective_evaluations"] == len(records) == 100
    predictions = lines(out / "predictions.jsonl")
    assert len(predictions) == 160
    linked = [p for p in predictions if p["evaluation_id"] is not None]
    assert [p["evaluation_id"] for p in linked] == list(range(21, 101))
    for prediction in linked:
        assert (
            prediction["candidate"]
            == records[prediction["evaluation_id"] - 1]["candidate"]
        )
    assert len(lines(out / "surrogate-updates.jsonl")) == 16
    assert summary.surrogate_fits == SurrogateFits(16, 0, 0)
    chosen = final["experiment"]
    assert (chosen["strategy"], chosen["surrogate"]) == ("individual_based", "rbf")
    assert chosen["training_strategy"] == "every_iteration"
    assert chosen["archive_management"] == "most_recent"
    assert read(out / "provenance.json")["surrogate"] == {
        "family": "rbf",
        "model_id": "cubic",
        "revision": version("scipy"),
        "backend": "scipy",
        "device": "cpu",
        "precision": "float64",
        "uses_in_context_learning": False,
        "settings": {
            "kernel": "cubic",
            "epsilon": 1.0,
            "degree": 1,
            "neighbors": None,
            "smoothing": 0.0,
        },
    }
    assert capsys.readouterr().err == ""


def test_surrogate_changes_nothing_if_every_candidate_is_evaluated(
    tmp_path: Path,
) -> None:
    everything = {
        "name": "individual_based",
        "parameters": {"evaluations_per_iteration": 10},
    }
    run_example(tmp_path / "baseline", "sphere_ga_baseline")
    run_example(tmp_path / "surrogate", "sphere_ga_ib_rbf", strategy=everything)
    baseline, surrogate = (
        (tmp_path / name / "out" / "evaluations.jsonl").read_bytes()
        for name in ("baseline", "surrogate")
    )
    assert surrogate == baseline


@pytest.mark.parametrize(
    "name", ["sphere_ga_ps_rbf", "sphere_ga_ps_kriging", "sphere_ga_gb_rbf"]
)
def test_a_third_of_the_proposed_candidates_is_evaluated(
    tmp_path: Path, name: str
) -> None:
    run_example(tmp_path, name)
    evaluated, predicted = (
        [record["iteration"] for record in lines(tmp_path / "out" / name)]
        for name in ("evaluations.jsonl", "predictions.jsonl")
    )
    later_iterations = range(2, 10)
    assert evaluated[20:] == [i for i in later_iterations for _ in range(10)]
    assert predicted == [i for i in later_iterations for _ in range(30)]


def test_every_evaluated_child_competes_with_its_own_parent(tmp_path: Path) -> None:
    run_example(tmp_path, "sphere_de_ps_rbf")
    out = tmp_path / "out"
    fitness = [record["fitness"] for record in measurements(out)]
    # The best 10 of the 20 initial candidates are the first parents. After that, the
    # best child of each parent is evaluated, in the order of the parents.
    parents = sorted(fitness[:20])[:10]
    for start in range(20, 100, 10):
        children = fitness[start : start + 10]
        parents = [min(pair) for pair in zip(parents, children, strict=True)]
    final = read(out / "final.json")["optimizer_diagnostics"]
    assert final["best_told_fitness"] == min(parents)
    assert final["mean_told_fitness"] == pytest.approx(sum(parents) / 10)


def test_candidates_with_the_highest_scores_are_evaluated(tmp_path: Path) -> None:
    run_example(tmp_path, "sphere_ga_ps_svc")
    predictions = lines(tmp_path / "out" / "predictions.jsonl")
    assert len(measurements(tmp_path / "out")) == 100
    assert {p["predicted_fitness"] for p in predictions} == {None}
    for iteration in range(2, 10):
        generation = [p for p in predictions if p["iteration"] == iteration]
        scores = sorted(p["predicted_score"] for p in generation)
        evaluated = [p for p in generation if p["evaluation_id"] is not None]
        assert sorted(p["predicted_score"] for p in evaluated) == scores[-10:]


def test_skipped_fits_are_reported_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The first fit gets 20 measurements, and every later one gets 5 more.
    monkeypatch.setattr(
        RBF,
        "unusable_rows",
        lambda self, X: "rows on a line" if len(X) in (30, 35, 45) else None,
    )
    message = "surrogate not refitted, keeping the previous model: rows on a line"
    with pytest.warns(UserWarning) as caught:
        summary = run_example(tmp_path, "sphere_ga_ib_rbf")
    assert [str(warning.message) for warning in caught] == [
        f"iteration {iteration}: {message}" for iteration in (4, 5, 7)
    ]
    assert capsys.readouterr().err == (
        "WARNING: the surrogate was NOT refitted in 3 of 16 due fits (longest streak: "
        "2). Those predictions came from an older model. See surrogate-updates.jsonl.\n"
    )
    out = tmp_path / "out"
    updates = lines(out / "surrogate-updates.jsonl")
    assert [u["iteration"] for u in updates if u["mode"] == "skipped"] == [4, 5, 7]
    assert summary.surrogate_fits == SurrogateFits(13, 3, 2)
    assert read(out / "final.json")["surrogate_fits"] == asdict(summary.surrogate_fits)
    snapshot = read(out / "snapshots" / "snapshot-000004.json")
    assert snapshot["surrogate_fits"] == asdict(SurrogateFits(2, 1, 1))


def test_run_that_never_uses_its_surrogate_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = example("sphere_ga_ib_rbf", tmp_path / "out")
    data["experiment"]["evaluation_budget"] = 22
    assert run_experiment(data).surrogate_fits == SurrogateFits(0, 0, 0)
    assert capsys.readouterr().err == (
        "WARNING: the surrogate was never used. The budget (22) ran out after the "
        "initial design (20).\n"
    )


def test_cli_prints_the_summary_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config(tmp_path / "config.json", tmp_path / "command")
    data = config(tmp_path / "unused.json", tmp_path / "python")
    monkeypatch.setattr("sys.argv", ["samabench", "run", str(tmp_path / "config.json")])
    assert cli.main() == 0
    printed = json.loads(capsys.readouterr().out)
    summary = json.loads(json.dumps(asdict(run_experiment(data))))
    assert printed == summary | {"output_dir": str(tmp_path / "command")}


def test_reruns_write_identical_evaluations(tmp_path: Path) -> None:
    contents = []
    for folder in ("a", "b"):
        run_example(tmp_path / folder, "sphere_ga_ib_rbf")
        contents.append((tmp_path / folder / "out" / "evaluations.jsonl").read_bytes())
    assert contents[0] == contents[1]


def test_run_whose_components_do_not_fit_together_writes_nothing(
    tmp_path: Path,
) -> None:
    bounds = {"lower": [-1.0] * 3, "upper": [1.0] * 3}
    with pytest.raises(ConfigurationError) as caught:
        run_example(tmp_path, space={"name": "continuous_space", "parameters": bounds})
    assert caught.value.code is IssueCode.INCOMPATIBLE_COMPONENTS
    assert not (tmp_path / "out").exists()


def test_provenance_has_the_seed_and_both_times(tmp_path: Path) -> None:
    config(tmp_path / "config.json", tmp_path / "out")
    run_experiment(tmp_path / "config.json")
    experiment = read(tmp_path / "out" / "provenance.json")["experiment"]
    assert experiment["seed"] == 7
    assert experiment["started_utc"] < experiment["ended_utc"]


def test_maximizing_problem_reports_its_largest_objective(tmp_path: Path) -> None:
    problem = FunctionProblem(lambda row: float(row[0]), ObjectiveDirection.MAXIMIZE)
    runner, out = make_runner(tmp_path, problem, budget=20, batch_size=5)
    summary = runner.run()
    records = measurements(out)
    objectives = [record["objective"] for record in records]
    assert objectives == [record["candidate"][0] for record in records]
    assert objectives == [-record["fitness"] for record in records]
    assert summary.best_objective == max(objectives)
    final = read(out / "final.json")
    assert final["progress"]["best_measured"]["objective"] == max(objectives)
    assert final["experiment"]["objective_direction"] == "maximize"
