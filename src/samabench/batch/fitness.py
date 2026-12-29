"""Calculates the real fitness of candidates that a run only predicted."""

import json
import math
import multiprocessing
import os
import signal
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from samabench.analysis.runs import CONFIG_FILE, read_runs
from samabench.archive.measured import MeasuredArchive
from samabench.batch.execute import duration_text, report_progress
from samabench.config.loader import load_config
from samabench.core.arrays import float_matrix
from samabench.core.records import MeasurementRecord
from samabench.errors import ConfigurationError, IssueCode, SAMAbenchError
from samabench.managed.evaluation import evaluate_candidates
from samabench.output.jsonl import JsonlWriter, read_rows
from samabench.output.writers import (
    CALCULATED_FITNESS_FILE,
    EVALUATIONS_FILE,
    PREDICTIONS_FILE,
)
from samabench.registry.builtins import problems

R = TypeVar("R")
# A larger relative difference than this is more than rounding.
_ROUNDING = 1e-9


@dataclass(frozen=True, slots=True)
class FitnessResult:
    """What became of the runs. ``str()`` sums it up as text.

    Args:
        calculated: The folders of the runs whose missing values were calculated.
        skipped: The folders of the runs without missing values.
        failed: The folders of the runs that still have missing values, each with the
            reason.
    """

    calculated: tuple[Path, ...]
    skipped: tuple[Path, ...]
    failed: tuple[tuple[Path, str], ...]

    def __str__(self) -> str:
        """Say how many runs there are of each kind, and why some failed."""
        counts = {
            "Calculated": len(self.calculated),
            "Skipped, because nothing was missing": len(self.skipped),
            "Failed": len(self.failed),
        }
        lines = [f"{what}: {number}" for what, number in counts.items() if number]
        return "\n".join(
            [*lines, *(f"   {folder}: {reason}" for folder, reason in self.failed)]
        )


def calculate_fitness(*folders: str | Path, at_once: int = 1) -> FitnessResult:
    """Calculate the real fitness of all candidates that finished runs only predicted.

    Each value is an evaluation of the problem, which can take long. It is saved at once
    to ``calculated-fitness.jsonl`` in the folder of the run, so an interrupted
    calculation continues where it stopped. No other file changes, and the values never
    count as evaluations of the run. Progress is printed to standard error.

    Before anything is calculated, one measured candidate of every run is evaluated again.
    If its value differs from the saved one, the problem has changed, and the run fails.

    Args:
        *folders: Folders of runs, or folders that contain them at any depth. Runs that are
            not finished do not count.
        at_once: How many runs to work on at the same time, each in a process of its own.
            A script that uses more than 1 needs the line
            ``if __name__ == "__main__":`` above its code.

    Returns:
        The folders of all runs. A run that fails does not stop the others and raises no
        error.

    Raises:
        ComparisonError: If one of the folders contains no run.
        ConfigurationError: If ``at_once`` is below 1.
    """
    if at_once < 1:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION,
            f"at_once must be at least 1, but is {at_once}",
        )
    runs = [run.folder for run in read_runs(*folders).runs]
    with _workers(min(at_once, len(runs))) as work_on:
        checks = list(work_on(_check, runs))
        skipped = [check.folder for check in checks if not check.missing]
        failed = [
            (check.folder, check.failure)
            for check in checks
            if check.failure is not None
        ]
        ready = [check for check in checks if check.missing and check.failure is None]
        seconds = sum(check.missing * check.seconds for check in ready) / at_once
        report_progress(
            f"{len(runs)} runs, {len(skipped)} without missing values, {len(failed)} "
            f"failed. {sum(check.missing for check in ready)} values to calculate, about "
            f"{duration_text(seconds)}"
        )
        calculated = []
        todo = [check.folder for check in ready]
        for number, (folder, failure) in enumerate(work_on(_calculate, todo), start=1):
            if failure is None:
                calculated.append(folder)
            else:
                failed.append((folder, failure))
            word = "calculated" if failure is None else "FAILED"
            report_progress(f"[{number}/{len(todo)}] {word} {folder}")
    return FitnessResult(tuple(calculated), tuple(skipped), tuple(failed))


@contextmanager
def _workers(
    number: int,
) -> Iterator[Callable[[Callable[[Path], R], Iterable[Path]], Iterable[R]]]:
    """Start processes that work on runs. An interruption stops them.

    Args:
        number: How many. With only one, this process does the work itself.

    Yields:
        A function like ``map``, which gives the results in the same order.
    """
    if number <= 1:
        yield map
        return
    # A new process is the same on every system. A copy of this one could stand still.
    context = multiprocessing.get_context("spawn")
    # Ctrl+C reaches all processes, but only this one has to react to it.
    ignored = (signal.SIGINT, signal.SIG_IGN)
    with context.Pool(number, signal.signal, ignored) as pool:
        yield pool.imap


@dataclass(frozen=True, slots=True)
class _Check:
    """What is known about a run before its values are calculated.

    Args:
        folder: The folder of the run.
        missing: How many values are missing.
        seconds: How long one evaluation takes.
        failure: Why the values cannot be calculated, or ``None`` if they can.
    """

    folder: Path
    missing: int
    seconds: float = 0
    failure: str | None = None


def _check(folder: Path) -> _Check:
    """Evaluate the first measured candidate of a run again, if values are missing.

    Args:
        folder: The folder of the run.
    """
    missing = len(_missing(folder))
    if not missing:
        return _Check(folder, 0)
    seconds: list[float] = []
    records: list[MeasurementRecord] = []
    try:
        with (folder / EVALUATIONS_FILE).open(encoding="utf-8") as lines:
            saved = json.loads(next(lines))
        _evaluate(folder, [saved["candidate"]], records.append, seconds.append)
    except SAMAbenchError as exc:
        return _Check(folder, missing, failure=str(exc))
    now = records[0].objective
    if not math.isclose(now, saved["objective"], rel_tol=_ROUNDING):
        reason = (
            "the problem has changed since the run: its first candidate had the value "
            f"{saved['objective']} and now has {now}"
        )
        return _Check(folder, missing, failure=reason)
    return _Check(folder, missing, seconds[0])


def _calculate(folder: Path) -> tuple[Path, str | None]:
    """Calculate all missing values of a run.

    Args:
        folder: The folder of the run.

    Returns:
        The same folder, and why a value is still missing, or ``None`` if none is.
    """
    file = folder / CALCULATED_FITNESS_FILE
    try:
        if file.exists():
            # An interruption can cut off the last line.
            os.truncate(file, file.read_bytes().rfind(b"\n") + 1)
        missing = _missing(folder)
        ids = list(missing)
        writer = JsonlWriter(file)

        def save(record: MeasurementRecord) -> None:
            """Write the fitness of one candidate.

            Args:
                record: Its evaluation.
            """
            prediction = ids[record.batch_position]
            writer.append([{"prediction_id": prediction, "fitness": record.fitness}])

        _evaluate(folder, list(missing.values()), save, lambda seconds: None)
        writer.sync()
    except (SAMAbenchError, OSError) as exc:
        return folder, str(exc)
    return folder, None


def _missing(folder: Path) -> dict[int, list[float]]:
    """List the candidates of a run that have neither a measured nor a calculated value.

    Args:
        folder: The folder of the run.

    Returns:
        The candidates by their ``prediction_id``.
    """
    known = {
        row["prediction_id"] for row in read_rows(folder / CALCULATED_FITNESS_FILE)
    }
    return {
        row["prediction_id"]: row["candidate"]
        for row in read_rows(folder / PREDICTIONS_FILE)
        if row["evaluation_id"] is None and row["prediction_id"] not in known
    }


def _evaluate(
    folder: Path,
    candidates: list[list[float]],
    save: Callable[[MeasurementRecord], None],
    add_seconds: Callable[[float], None],
) -> None:
    """Evaluate candidates with the problem of a run, in the same way as a run does.

    Args:
        folder: The folder of the run.
        candidates: The candidates.
        save: Receives each result at once.
        add_seconds: Is told after each evaluation how long it took.

    Raises:
        SAMAbenchError: If the problem cannot be built or an evaluation fails.
    """
    chosen = load_config(folder / CONFIG_FILE).problem
    problem = problems.create(chosen.name, chosen.parameters)
    archive = MeasuredArchive(problem.objective_direction)
    matrix = float_matrix(candidates, "the candidates")
    evaluate_candidates(problem, matrix, 1, archive, save, add_seconds)
