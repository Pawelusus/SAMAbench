import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from samabench import RunSummary, cli, run_experiment
from samabench.core.constants import ObjectiveDirection
from samabench.errors import ConfigurationError, IssueCode
from tests.doubles import FunctionProblem
from tests.helpers import config, make_runner

EXAMPLES = Path(__file__).parents[2] / "examples"


def run_example(
    folder: Path, name: str = "sphere_random_search", **sections: Any
) -> RunSummary:
    """Run an example config in a folder, with some sections replaced."""
    data = json.loads((EXAMPLES / f"{name}.json").read_text()) | sections
    data["experiment"]["output_dir"] = str(folder / "out")
    return run_experiment(data)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def measurements(out: Path) -> list[Any]:
    return [
        json.loads(line) for line in (out / "evaluations.jsonl").read_text().split()
    ]


@pytest.mark.parametrize(
    "example,optimizer",
    [
        ("sphere_random_search", "random_search"),
        ("sphere_ga_baseline", "genetic_algorithm"),
    ],
)
def test_baseline_run_uses_its_budget(
    tmp_path: Path, example: str, optimizer: str
) -> None:
    summary = run_example(tmp_path / "run", example)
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
        "name": example,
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


def test_cli_prints_the_summary_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config(tmp_path / "config.json", tmp_path / "command")
    data = config(tmp_path / "unused.json", tmp_path / "python")
    monkeypatch.setattr("sys.argv", ["samabench", str(tmp_path / "config.json")])
    assert cli.main() == 0
    printed = json.loads(capsys.readouterr().out)
    summary = json.loads(json.dumps(asdict(run_experiment(data))))
    assert printed == summary | {"output_dir": str(tmp_path / "command")}


@pytest.mark.parametrize("example", ["sphere_random_search", "sphere_ga_baseline"])
def test_reruns_write_identical_evaluations(tmp_path: Path, example: str) -> None:
    contents = []
    for name in ("a", "b"):
        run_example(tmp_path / name, example)
        contents.append((tmp_path / name / "out" / "evaluations.jsonl").read_bytes())
    assert contents[0] == contents[1]


def test_config_can_replace_the_space_of_the_problem(tmp_path: Path) -> None:
    def space(dimension: int) -> dict[str, Any]:
        bounds = {"lower": [-100.0] * dimension, "upper": [100.0] * dimension}
        return {"name": "continuous_space", "parameters": bounds}

    run_example(tmp_path / "default")
    run_example(tmp_path / "wide", space=space(2))
    with pytest.raises(ConfigurationError) as caught:
        run_example(tmp_path / "wrong", space=space(3))
    assert caught.value.code is IssueCode.INCOMPATIBLE_COMPONENTS
    assert not (tmp_path / "wrong" / "out").exists()
    largest = {
        name: max(
            abs(value)
            for record in measurements(tmp_path / name / "out")
            for value in record["candidate"]
        )
        for name in ("default", "wide")
    }
    assert largest["default"] <= 5 < largest["wide"] <= 100
    resolved = read(tmp_path / "default" / "out" / "resolved-config.json")
    assert resolved["space"]["parameters"] == {"lower": [-5.0] * 2, "upper": [5.0] * 2}


def test_provenance_describes_the_run(tmp_path: Path) -> None:
    config(tmp_path / "config.json", tmp_path / "out")
    run_experiment(tmp_path / "config.json")
    experiment = read(tmp_path / "out" / "provenance.json")["experiment"]
    assert experiment["seed"] == 7
    assert experiment["started_utc"] < experiment["ended_utc"]


def test_null_interval_switches_snapshots_off(tmp_path: Path) -> None:
    config(tmp_path / "config.json", tmp_path / "out", interval=None)
    run_experiment(tmp_path / "config.json")
    assert not (tmp_path / "out" / "snapshots").exists()
    assert (tmp_path / "out" / "final.json").exists()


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
