"""Evaluates candidates one at a time and saves each result at once."""

from collections.abc import Callable, Sequence
from time import perf_counter

from samabench.archive.measured import MeasuredArchive, is_finite_number
from samabench.core.arrays import FloatMatrix
from samabench.core.problem import Problem
from samabench.core.records import MeasurementRecord
from samabench.core.run_writer import RunWriter
from samabench.errors import IssueCode, ObjectiveError


def evaluate_candidates(
    problem: Problem,
    candidates: FloatMatrix,
    iteration: int,
    archive: MeasuredArchive,
    writer: RunWriter,
    add_seconds: Callable[[float], None],
) -> list[MeasurementRecord]:
    """Give every candidate an objective evaluation.

    An evaluation can take hours, so each result is stored and written before the next
    candidate is evaluated. If one fails, the others are still evaluated.

    Args:
        problem: The problem to optimize.
        candidates: One candidate per row, read-only.
        iteration: The iteration that evaluates them, from 1.
        archive: Stores the measurements.
        writer: Saves each measurement as soon as it is made.
        add_seconds: Is told after each evaluation how long it took, even if it failed.

    Returns:
        One record per candidate, in the same order.

    Raises:
        ObjectiveError: If any evaluation failed, after all candidates had their turn.
            The message names every candidate that failed.
    """
    records: list[MeasurementRecord] = []
    failures: dict[int, Exception] = {}
    for position, candidate in enumerate(candidates):
        start = perf_counter()
        try:
            value = _single_value(problem.evaluate_batch(candidate[None, :]))
        except Exception as exc:
            failures[position] = exc
            continue
        finally:
            add_seconds(perf_counter() - start)
        record = archive.append(iteration, position, candidate, value)
        writer.measurement(record)
        records.append(record)
    if failures:
        details = "; ".join(
            f"candidate {position} {candidates[position].tolist()}: "
            f"{type(exc).__name__}: {exc}"
            for position, exc in failures.items()
        )
        raise ObjectiveError(
            IssueCode.OBJECTIVE_ERROR,
            f"{len(failures)} of {len(candidates)} evaluations failed in iteration "
            f"{iteration}: {details}",
        ) from next(iter(failures.values()))
    return records


def _single_value(returned: Sequence[float]) -> float:
    """Take the objective value out of what a problem returned for one candidate.

    Args:
        returned: The result of ``evaluate_batch`` for a matrix with one row.

    Raises:
        TypeError: If it is not a sequence.
        ValueError: If it does not hold exactly one finite number.
    """
    values = list(returned)
    if len(values) != 1 or not is_finite_number(values[0]):
        raise ValueError(f"returned {returned!r} instead of one finite number")
    return float(values[0])
