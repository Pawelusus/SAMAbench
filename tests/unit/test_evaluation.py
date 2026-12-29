import math
from collections.abc import Callable
from typing import Any

import pytest

from samabench.archive.measured import MeasuredArchive
from samabench.core.arrays import FloatVector, float_matrix
from samabench.core.constants import ObjectiveDirection
from samabench.errors import IssueCode, ObjectiveError, OutputError
from samabench.managed.evaluation import evaluate_candidates
from tests.doubles import FunctionProblem, InMemoryRunWriter

CANDIDATES = float_matrix([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], "the candidates")


def evaluate(
    problem: Any,
    archive: MeasuredArchive,
    writer: Any,
    add_seconds: Callable[[float], None] = lambda seconds: None,
) -> list[Any]:
    return evaluate_candidates(
        problem, CANDIDATES, 4, archive, writer.measurement, add_seconds
    )


@pytest.fixture
def archive() -> MeasuredArchive:
    return MeasuredArchive(ObjectiveDirection.MINIMIZE)


def test_each_value_is_saved_before_the_next_evaluation(
    archive: MeasuredArchive,
) -> None:
    writer = InMemoryRunWriter()
    saved_before = []

    def value(candidate: FloatVector) -> float:
        saved_before.append((archive.count, len(writer.measurements)))
        return 10 * float(candidate[0])

    records = evaluate(FunctionProblem(value), archive, writer)
    assert saved_before == [(0, 0), (1, 1), (2, 2)]
    assert records == writer.measurements == list(archive.records)
    assert [(r.iteration, r.batch_position, r.objective) for r in records] == [
        (4, 0, 10.0),
        (4, 1, 20.0),
        (4, 2, 30.0),
    ]


def test_other_candidates_are_evaluated_after_a_failure(
    archive: MeasuredArchive,
) -> None:
    def value(candidate: FloatVector) -> float:
        if candidate[0] == 2.0:
            raise RuntimeError("the simulation crashed")
        return float(candidate[0])

    writer = InMemoryRunWriter()
    with pytest.raises(ObjectiveError) as caught:
        evaluate(FunctionProblem(value), archive, writer)
    assert caught.value.code is IssueCode.OBJECTIVE_ERROR
    assert "1 of 3 evaluations failed in iteration 4" in str(caught.value)
    assert "candidate 1 [2.0, 0.0]: RuntimeError: the simulation crashed" in str(
        caught.value
    )
    assert isinstance(caught.value.__cause__, RuntimeError)
    assert [r.batch_position for r in writer.measurements] == [0, 2]
    assert archive.count == 2


def test_time_of_every_evaluation_is_reported(
    archive: MeasuredArchive, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [100.0]
    monkeypatch.setattr("samabench.managed.evaluation.perf_counter", lambda: clock[0])

    def value(candidate: FloatVector) -> float:
        clock[0] += candidate[0]
        if candidate[0] == 2.0:
            raise RuntimeError("the simulation crashed")
        return 1.0

    class SlowDisk(InMemoryRunWriter):
        def measurement(self, record: object) -> None:
            clock[0] += 50.0

    reported: list[float] = []
    with pytest.raises(ObjectiveError):
        evaluate(FunctionProblem(value), archive, SlowDisk(), reported.append)
    assert reported == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "returned", [[], [1.0, 2.0], [math.nan], [math.inf], [True], ["1"], [None], 1.0]
)
def test_anything_but_one_finite_number_is_a_failure(
    archive: MeasuredArchive, returned: object
) -> None:
    class OddProblem:
        def evaluate_batch(self, X: object) -> object:
            return returned

    with pytest.raises(ObjectiveError, match="3 of 3"):
        evaluate(OddProblem(), archive, InMemoryRunWriter())
    assert archive.count == 0


def test_error_of_the_writer_is_not_blamed_on_the_problem(
    archive: MeasuredArchive,
) -> None:
    class FullDisk:
        def measurement(self, record: object) -> None:
            raise OutputError(IssueCode.OUTPUT_ERROR, "the disk is full")

    with pytest.raises(OutputError, match="the disk is full"):
        evaluate(FunctionProblem(lambda candidate: 1.0), archive, FullDisk())
    assert archive.count == 1
