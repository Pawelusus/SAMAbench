"""The measured archive: every measurement of one run."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from samabench.core.enums import ObjectiveDirection
from samabench.errors import ContractError, IssueCode

_FITNESS_SIGNS = {ObjectiveDirection.MINIMIZE: 1.0, ObjectiveDirection.MAXIMIZE: -1.0}


def is_finite_number(value: object) -> bool:
    """Whether ``value`` is a finite Python or NumPy integer or float.

    A Boolean is not a number here.
    """
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


def _is_candidate(row: object) -> bool:
    return (
        isinstance(row, Sequence) and len(row) > 0 and all(map(is_finite_number, row))
    )


@dataclass(frozen=True, slots=True)
class Measurement:
    """The stored record of one objective evaluation.

    ``objective`` is the raw value the problem returned. ``fitness`` is the same value
    oriented so that lower is always better.
    """

    evaluation_id: int
    iteration: int
    batch_position: int
    candidate: tuple[float, ...]
    objective: float
    fitness: float


@dataclass
class MeasuredArchive:
    """The append-only store of all measurements of one run."""

    direction: ObjectiveDirection
    _records: list[Measurement] = field(default_factory=list)

    def append_batch(
        self,
        iteration: int,
        candidates: Sequence[Sequence[float]],
        values: Sequence[float],
    ) -> tuple[Measurement, ...]:
        """Store one batch of objective values and return its new measurements.

        The whole batch is checked first, so an invalid one stores nothing.
        """
        if len(candidates) != len(values):
            raise ContractError(
                IssueCode.INTERNAL_CONTRACT_ERROR,
                f"{len(candidates)} candidates came with {len(values)} values",
            )
        for position, (candidate, value) in enumerate(
            zip(candidates, values, strict=True)
        ):
            if not _is_candidate(candidate) or not is_finite_number(value):
                raise ContractError(
                    IssueCode.INTERNAL_CONTRACT_ERROR,
                    f"batch position {position} holds an invalid candidate or value: "
                    f"{candidate!r}, {value!r}",
                )
        # The only place where the objective direction is applied.
        sign = _FITNESS_SIGNS[self.direction]
        first_id = len(self._records) + 1
        records = tuple(
            Measurement(
                first_id + position,
                iteration,
                position,
                tuple(map(float, candidate)),
                float(value),
                sign * float(value),
            )
            for position, (candidate, value) in enumerate(
                zip(candidates, values, strict=True)
            )
        )
        self._records.extend(records)
        return records

    @property
    def records(self) -> tuple[Measurement, ...]:
        """All measurements, in the order they were made."""
        return tuple(self._records)

    @property
    def count(self) -> int:
        """The number of measurements."""
        return len(self._records)

    @property
    def best(self) -> Measurement | None:
        """The measurement with the lowest fitness; ties go to the earlier one."""
        return min(
            self._records, key=lambda r: (r.fitness, r.evaluation_id), default=None
        )
