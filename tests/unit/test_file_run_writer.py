import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from samabench.core.arrays import float_vector
from samabench.core.constants import (
    StopReason,
    SurrogateUpdateMode,
    SurrogateUpdateReason,
)
from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)
from samabench.core.run_writer import RunStatus, SurrogateFits, SurrogateSeconds
from samabench.core.strategy import OptimizerDeclarations
from samabench.errors import ComponentError, IssueCode, OutputError
from samabench.initial_designs.latin_hypercube import create_latin_hypercube
from samabench.managed.managed_algorithm import ManagedAlgorithm
from samabench.optimizers.random_search import RandomSearch
from samabench.output.jsonl import JsonlWriter
from samabench.output.writers import FileRunWriter
from samabench.problems.sphere import Sphere
from samabench.spaces.continuous_space import ContinuousSpace
from samabench.strategies.baseline import create_baseline

EXPERIMENT = {"name": "test", "seed": 7}
CANDIDATE = float_vector([0.5, -2.0], "the candidate")
MEASUREMENT = MeasurementRecord(21, 3, 1, CANDIDATE, 4.25, -4.25)
PREDICTION = PredictionRecord(1, 3, 1, 0, CANDIDATE, 1.5, 0, 21)
UPDATE = SurrogateUpdateRecord(
    update_index=0,
    iteration=3,
    completed_iterations=2,
    objective_evaluations=20,
    mode=SurrogateUpdateMode.INITIAL_FIT,
    reason=SurrogateUpdateReason.INITIALIZATION,
    skip_cause=None,
    selected_rows=1,
    evaluation_ids=(20,),
    data_hash="sha256:9f2c",
    features="unit_cube",
    targets=None,
    fit_seconds=0.25,
)


def status(completed: int, *, surrogate: bool = False) -> RunStatus:
    return RunStatus(
        completed_iterations=completed,
        objective_evaluations=30,
        evaluation_budget=100,
        best=MEASUREMENT,
        optimizer_diagnostics={"step": 0.5},
        surrogate_fits=SurrogateFits(4, 1, 1) if surrogate else None,
        surrogate_seconds=SurrogateSeconds(1.5, 0.25) if surrogate else None,
    )


def run_writer(folder: Path, interval: int | None = None) -> FileRunWriter:
    """Build a writer for a run that already has one measurement."""
    writer = FileRunWriter(folder, experiment=EXPERIMENT, snapshot_interval=interval)
    writer.measurement(MEASUREMENT)
    return writer


def read(path: Path, time: str = "timestamp_utc") -> Any:
    """Read a JSON file, and check that its time is one with a time zone."""
    content = json.loads(path.read_text(encoding="utf-8"))
    assert datetime.fromisoformat(content.pop(time)).tzinfo is not None
    return content


def lines(path: Path) -> list[Any]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_record_is_in_its_file_at_once(tmp_path: Path) -> None:
    writer = run_writer(tmp_path)
    for count in (2, 3):
        writer.measurement(MEASUREMENT)
        measurements = lines(tmp_path / "evaluations.jsonl")
        assert [line["evaluation_id"] for line in measurements] == [21] * count
    writer.predictions([PREDICTION, PREDICTION])
    assert len(lines(tmp_path / "predictions.jsonl")) == 2
    writer.surrogate_update(UPDATE)
    assert len(lines(tmp_path / "surrogate-updates.jsonl")) == 1


def test_run_without_a_surrogate_has_no_files_for_it(tmp_path: Path) -> None:
    run_writer(tmp_path).iteration_completed(status(1))
    assert [path.name for path in tmp_path.iterdir()] == ["evaluations.jsonl"]


@pytest.mark.parametrize(
    "interval,written", [(None, []), (1, [1, 2, 3, 4, 5]), (2, [2, 4]), (9, [])]
)
def test_snapshots_are_written_when_they_are_due(
    tmp_path: Path, interval: int | None, written: list[int]
) -> None:
    writer = run_writer(tmp_path, interval)
    for completed in range(1, 6):
        writer.iteration_completed(status(completed))
    assert sorted(path.name for path in tmp_path.glob("snapshots/*")) == [
        f"snapshot-{completed:06d}.json" for completed in written
    ]


def test_snapshot_describes_the_progress(tmp_path: Path) -> None:
    run_writer(tmp_path, 2).iteration_completed(status(2))
    assert read(tmp_path / "snapshots" / "snapshot-000002.json") == {
        "schema": "samabench.observational-output.v2",
        "kind": "periodic",
        "resumable": False,
        "experiment": EXPERIMENT,
        "progress": {
            "completed_iterations": 2,
            "objective_evaluations": 30,
            "evaluation_budget": 100,
            "best_measured": {
                "evaluation_id": 21,
                "iteration": 3,
                "candidate": [0.5, -2.0],
                "objective": 4.25,
                "fitness": -4.25,
            },
        },
        "results_file": "evaluations.jsonl",
        "predictions_file": None,
        "surrogate_updates_file": None,
        "optimizer_diagnostics": {"step": 0.5},
        "surrogate_fits": None,
        "surrogate_seconds": None,
    }


def test_snapshot_describes_the_work_of_a_surrogate(tmp_path: Path) -> None:
    run_writer(tmp_path, 2).iteration_completed(status(2, surrogate=True))
    snapshot = read(tmp_path / "snapshots" / "snapshot-000002.json")
    assert snapshot["predictions_file"] == "predictions.jsonl"
    assert snapshot["surrogate_updates_file"] == "surrogate-updates.jsonl"
    assert snapshot["surrogate_fits"] == {
        "done": 4,
        "skipped": 1,
        "longest_skip_streak": 1,
    }
    assert snapshot["surrogate_seconds"] == {"fit": 1.5, "predict": 0.25}


def test_measurements_reach_the_disk_before_any_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reports_at_sync: list[int] = []
    monkeypatch.setattr(
        JsonlWriter,
        "sync",
        lambda self: reports_at_sync.append(len(list(tmp_path.rglob("*.json")))),
    )
    writer = run_writer(tmp_path, 2)
    for completed in (1, 2, 3):
        writer.iteration_completed(status(completed))
    writer.final(status(3), StopReason.BUDGET)
    assert reports_at_sync == [0, 0, 1, 1]


def test_final_result_is_the_last_snapshot_and_the_stop_reason(tmp_path: Path) -> None:
    writer = run_writer(tmp_path, 2)
    writer.iteration_completed(status(2))
    writer.final(status(2), StopReason.BUDGET)
    snapshot = read(tmp_path / "snapshots" / "snapshot-000002.json")
    assert read(tmp_path / "final.json") == {
        **snapshot,
        "kind": "final",
        "stop_reason": "budget",
    }


def test_run_of_the_managed_algorithm_is_written_completely(tmp_path: Path) -> None:
    space = ContinuousSpace([-5.0], [5.0])
    algorithm = ManagedAlgorithm(
        problem=Sphere(1),
        space=space,
        initial_design=create_latin_hypercube(size=4, seed=1),
        optimizer=RandomSearch(space, np.random.default_rng(1), batch_size=3),
        strategy=create_baseline(),
        declarations=OptimizerDeclarations(3, 3, None),
        evaluation_budget=12,
    )
    writer = FileRunWriter(tmp_path, experiment=EXPERIMENT, snapshot_interval=2)
    stop_reason = algorithm.run(writer)
    writer.final(algorithm.status, stop_reason)
    measurements = lines(tmp_path / "evaluations.jsonl")
    assert [line["iteration"] for line in measurements] == [1] * 4 + [2] * 3 + [3] * 3
    assert [path.name for path in tmp_path.glob("snapshots/*")] == [
        "snapshot-000002.json"
    ]
    progress = read(tmp_path / "final.json")["progress"]
    assert progress["completed_iterations"] == 3
    assert progress["objective_evaluations"] == 10
    best = min(measurements, key=lambda line: line["objective"])
    assert progress["best_measured"].items() <= best.items()


def test_failure_is_described_with_its_notes(tmp_path: Path) -> None:
    error = ComponentError(IssueCode.COMPONENT_ERROR, "the optimizer's tell raised")
    error.add_note("provenance.json has no end time")
    writer = run_writer(tmp_path, 2)
    for completed in (1, 2, 3):
        writer.iteration_completed(status(completed))
    writer.failed(error, status(3))
    assert read(tmp_path / "failed.json", time="failed_at_utc") == {
        "schema": "samabench.failed-run.v2",
        "kind": "failed",
        "resumable": False,
        "issue_code": "COMPONENT_ERROR",
        "message": "the optimizer's tell raised",
        "notes": ["provenance.json has no end time"],
        "experiment_name": "test",
        "completed_iterations": 3,
        "objective_evaluations": 30,
        "evaluation_budget": 100,
        "last_completed_snapshot": "snapshots/snapshot-000002.json",
        "results_file": "evaluations.jsonl",
        "surrogate_fits": None,
        "surrogate_seconds": None,
    }


def test_failure_is_reported_even_if_the_disk_refuses_the_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: JsonlWriter) -> None:
        raise OutputError(IssueCode.OUTPUT_ERROR, "disk error")

    writer = run_writer(tmp_path)
    monkeypatch.setattr(JsonlWriter, "sync", refuse)
    error = ComponentError(IssueCode.COMPONENT_ERROR, "the optimizer's ask raised")
    writer.failed(error, status(0, surrogate=True))
    failed = read(tmp_path / "failed.json", time="failed_at_utc")
    assert failed["issue_code"] == "COMPONENT_ERROR"
    assert failed["notes"] == ["a power cut could lose measurements: disk error"]
    assert failed["last_completed_snapshot"] is None
    assert failed["surrogate_fits"]["done"] == 4
