import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, NoReturn

import pytest

from samabench.config.loader import load_config
from samabench.errors import IssueCode, ObjectiveError, OutputError
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.registry.builtins import optimizers, spaces
from samabench.runner.experiment import Runner
from tests.helpers import config


class FailingProblem:
    identity = "failing"
    objective_direction = "minimize"

    def __init__(self) -> None:
        self.calls = 0

    def evaluate_batch(
        self, candidates: Sequence[Sequence[float]]
    ) -> tuple[float, ...]:
        self.calls += 1
        if self.calls == 3:
            raise RuntimeError("boom")
        return tuple(sum(x * x for x in candidate) for candidate in candidates)


def make_runner(
    path: Path,
    problem: Any,
    *,
    iterations: int = 4,
    interval: int | None = 1,
    batch_size: int = 1,
) -> tuple[Runner, Path]:
    out = path.parent / "out"
    data = config(path, out, iterations, interval)
    data["optimizer"]["parameters"]["batch_size"] = batch_size
    path.write_text(json.dumps(data))
    cfg = load_config(path)
    space = spaces.create(cfg.space.name, **cfg.space.parameters)
    optimizer = optimizers.create(
        cfg.optimizer.name,
        space=space,
        seed=cfg.experiment.seed,
        **cfg.optimizer.parameters,
    )
    return Runner(
        cfg,
        space,
        problem,
        optimizer,
        EvaluationWriter(out / "evaluations.jsonl"),
        RunWriters(out),
    ), out


def test_objective_failure_writes_failed_and_preserves_snapshots(
    tmp_path: Path,
) -> None:
    runner, out = make_runner(tmp_path / "c.json", FailingProblem())
    with pytest.raises(ObjectiveError) as caught:
        runner.run()
    assert caught.value.code is IssueCode.OBJECTIVE_ERROR
    assert (out / "snapshots" / "snapshot-000001.json").exists()
    assert (out / "snapshots" / "snapshot-000002.json").exists()
    failed = json.loads((out / "failed.json").read_text())
    assert failed["kind"] == "failed"
    assert failed["issue_code"] == "OBJECTIVE_ERROR"
    assert not (out / "final.json").exists()


def test_jsonl_failure_prevents_successful_final(tmp_path: Path) -> None:
    runner, out = make_runner(
        tmp_path / "c.json", FailingProblem(), iterations=2, interval=None
    )

    class BrokenEvaluationWriter:
        def append(self, records: Iterable[object]) -> NoReturn:
            raise OutputError(IssueCode.OUTPUT_ERROR, "jsonl unavailable")

    runner.evaluation_writer = BrokenEvaluationWriter()
    with pytest.raises(OutputError):
        runner.run()
    assert not (out / "final.json").exists()


def test_snapshot_failure_prevents_successful_final(tmp_path: Path) -> None:
    runner, out = make_runner(
        tmp_path / "c.json", FailingProblem(), iterations=2, interval=1
    )

    def broken_snapshot(*args: object, **kwargs: object) -> NoReturn:
        raise OutputError(IssueCode.OUTPUT_ERROR, "snapshot unavailable")

    runner.writers.snapshot = broken_snapshot
    with pytest.raises(OutputError):
        runner.run()
    assert not (out / "final.json").exists()


def test_final_failure_is_explicit(tmp_path: Path) -> None:
    runner, out = make_runner(
        tmp_path / "c.json", FailingProblem(), iterations=2, interval=None
    )

    def broken_final(*args: object, **kwargs: object) -> NoReturn:
        raise OutputError(IssueCode.OUTPUT_ERROR, "final unavailable")

    runner.writers.final = broken_final
    with pytest.raises(OutputError):
        runner.run()
    assert not (out / "final.json").exists()


def test_failed_report_error_is_secondary(tmp_path: Path) -> None:
    runner, _ = make_runner(
        tmp_path / "c.json", FailingProblem(), iterations=4, interval=None
    )

    def broken_failed(*args: object, **kwargs: object) -> NoReturn:
        raise OutputError(IssueCode.OUTPUT_ERROR, "failed report unavailable")

    runner.writers.failed = broken_failed
    with pytest.raises(ObjectiveError) as caught:
        runner.run()
    assert caught.value.code is IssueCode.OBJECTIVE_ERROR
    assert any(
        "secondary failure" in note for note in getattr(caught.value, "__notes__", [])
    )


def test_batch_size_separates_iterations_and_evaluations(tmp_path: Path) -> None:
    from samabench.problems.sphere import Sphere

    runner, _ = make_runner(
        tmp_path / "c.json", Sphere(), iterations=3, interval=None, batch_size=2
    )
    summary = runner.run()
    assert summary.iterations_completed == 3
    assert summary.objective_evaluations == 6
    assert runner.archive.count == 6
