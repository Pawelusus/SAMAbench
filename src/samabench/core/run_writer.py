"""What a run reports while it is going, and to whom."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)


@dataclass(frozen=True, slots=True)
class SurrogateFits:
    """How many surrogate fits were done and skipped so far.

    Args:
        done: Fits that were done.
        skipped: Fits that were due but skipped, because the surrogate could not use the
            selected measurements.
        longest_skip_streak: The most fits skipped in a row.
    """

    done: int
    skipped: int
    longest_skip_streak: int


@dataclass(frozen=True, slots=True)
class SurrogateSeconds:
    """How long the surrogate has worked so far, in seconds.

    Args:
        fit: The total time of all fits.
        predict: The total time of all predictions.
    """

    fit: float
    predict: float


@dataclass(frozen=True, slots=True, eq=False)
class RunStatus:
    """The progress of a run.

    Args:
        completed_iterations: Iterations that are complete.
        objective_evaluations: Objective evaluations made so far.
        evaluation_budget: The most objective evaluations the run may make.
        best: The measurement with the lowest fitness, or ``None`` before the first one.
        optimizer_diagnostics: What the optimizer last said about its state, or ``None``
            before the first completed iteration.
        evaluation_seconds: The total time of all objective evaluations, including those
            that failed.
        surrogate_fits: The number of fits, or ``None`` without a surrogate.
        surrogate_seconds: The time spent, or ``None`` without a surrogate.
    """

    completed_iterations: int
    objective_evaluations: int
    evaluation_budget: int
    best: MeasurementRecord | None
    optimizer_diagnostics: dict[str, object] | None
    evaluation_seconds: float
    surrogate_fits: SurrogateFits | None
    surrogate_seconds: SurrogateSeconds | None


class RunWriter(Protocol):
    """Receives the records of a run as they are made."""

    def measurement(self, record: MeasurementRecord) -> None:
        """Save one measurement, before the next objective evaluation starts.

        Args:
            record: The new measurement.
        """

    def predictions(self, records: Sequence[PredictionRecord]) -> None:
        """Save the predictions of one iteration.

        Args:
            records: The predictions, in the order they were made.
        """

    def surrogate_update(self, record: SurrogateUpdateRecord) -> None:
        """Save one surrogate fit, or one that was due but skipped.

        Args:
            record: What happened in the fit.
        """

    def iteration_completed(self, status: RunStatus) -> None:
        """Note that an iteration is complete.

        Args:
            status: The progress of the run, this iteration included.
        """
