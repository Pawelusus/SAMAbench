import json
from pathlib import Path

import pytest

from samabench import calculate_fitness
from samabench.core.arrays import FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.errors import ConfigurationError
from samabench.registry.builtins import problems
from tests.doubles import FunctionProblem
from tests.helpers import write_run

MISSING = {2: [0.0, 2.0], 3: [3.0, 0.0]}


def write_predicted_run(folder: Path, objective: float = 5.0) -> Path:
    """Write a run on Sphere with one evaluated candidate and two that are not."""
    write_run(folder, [objective])
    row = {"candidate": [1.0, 2.0], "objective": objective}
    (folder / "evaluations.jsonl").write_text(json.dumps(row) + "\n")
    rows = [{"prediction_id": 1, "candidate": [1.0, 2.0], "evaluation_id": 1}]
    rows += [
        {"prediction_id": number, "candidate": candidate, "evaluation_id": None}
        for number, candidate in MISSING.items()
    ]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    (folder / "predictions.jsonl").write_text(text)
    return folder


def calculated(folder: Path) -> list[tuple[int, float]]:
    """Read the values that were calculated."""
    lines = (folder / "calculated-fitness.jsonl").read_text().splitlines()
    return [(row["prediction_id"], row["fitness"]) for row in map(json.loads, lines)]


def test_only_missing_values_are_calculated(tmp_path: Path) -> None:
    run = write_predicted_run(tmp_path / "run")
    before = {file: file.read_bytes() for file in run.iterdir()}
    without_surrogate = write_run(tmp_path / "without", surrogate=None)
    result = calculate_fitness(tmp_path)
    assert (result.calculated, result.failed) == ((run,), ())
    assert result.skipped == (without_surrogate,)
    assert calculated(run) == [(2, 4.0), (3, 9.0)]
    assert {file: file.read_bytes() for file in before} == before
    assert len(list(run.iterdir())) == len(before) + 1
    # Nothing is left to do.
    result = calculate_fitness(tmp_path)
    assert result.calculated == () and len(result.skipped) == 2
    assert len(calculated(run)) == 2


def test_interrupted_calculation_continues(tmp_path: Path) -> None:
    run = write_predicted_run(tmp_path / "run")
    # Another value than Sphere has shows that it is not calculated again.
    lines = '{"fitness":4.5,"prediction_id":2}\n{"fitness":9.0,"predic'
    (run / "calculated-fitness.jsonl").write_text(lines)
    assert calculate_fitness(run).calculated == (run,)
    assert calculated(run) == [(2, 4.5), (3, 9.0)]


def test_run_fails_if_its_problem_has_changed(tmp_path: Path) -> None:
    changed = write_predicted_run(tmp_path / "changed", 5.1)
    rounded = write_predicted_run(tmp_path / "rounded", 5 + 1e-12)
    # Otherwise, both would be the same run.
    config = json.loads((rounded / "resolved-config.json").read_text())
    config["experiment"]["seed"] = 2
    (rounded / "resolved-config.json").write_text(json.dumps(config))
    result = calculate_fitness(tmp_path)
    assert result.calculated == (rounded,)
    ((folder, reason),) = result.failed
    assert folder == changed
    assert "had the value 5.1 and now has 5.0" in reason
    assert not (changed / "calculated-fitness.jsonl").exists()
    assert str(result).startswith("Calculated: 1\nFailed: 1\n   ")


def test_fitness_of_a_maximized_problem_is_negative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    problem = FunctionProblem(lambda row: float(row.sum()), ObjectiveDirection.MAXIMIZE)
    monkeypatch.setattr(problems, "create", lambda name, parameters: problem)
    run = write_predicted_run(tmp_path / "run", 3.0)
    assert calculate_fitness(run).calculated == (run,)
    assert calculated(run) == [(2, -2.0), (3, -3.0)]


def test_other_values_are_saved_if_an_evaluation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def value(row: FloatVector) -> float:
        if row[1] == 2 and row[0] == 0:
            raise RuntimeError("the simulation crashed")
        return float(row @ row)

    problem = FunctionProblem(value)
    monkeypatch.setattr(problems, "create", lambda name, parameters: problem)
    run = write_predicted_run(tmp_path / "run")
    ((_, reason),) = calculate_fitness(run).failed
    assert "the simulation crashed" in reason
    assert calculated(run) == [(3, 9.0)]


def test_at_least_one_run_at_once(tmp_path: Path) -> None:
    with pytest.raises(
        ConfigurationError, match="at_once must be at least 1, but is 0"
    ):
        calculate_fitness(tmp_path, at_once=0)
