"""The measured archive: every measurement of one run."""

import math
from dataclasses import dataclass, field

import numpy as np

from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.core.records import MeasurementRecord
from samabench.errors import ContractError, IssueCode

_FITNESS_SIGNS = {ObjectiveDirection.MINIMIZE: 1.0, ObjectiveDirection.MAXIMIZE: -1.0}


def is_finite_number(value: object) -> bool:
    """Tell whether a value is a finite Python or NumPy integer or float.

    A Boolean is not a number here.

    Args:
        value: The value to check, of any type.
    """
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer too large for a float
        return False


@dataclass
class MeasuredArchive:
    """The append-only store of all measurements of one run.

    Args:
        direction: Whether low or high objective values are better.
        _records: The measurements stored so far. The archive fills this list itself.
    """

    direction: ObjectiveDirection
    _records: list[MeasurementRecord] = field(default_factory=list)

    def append(
        self, iteration: int, position: int, candidate: FloatVector, value: float
    ) -> MeasurementRecord:
        """Store the objective value of one candidate.

        Args:
            iteration: The iteration that made the measurement, from 1.
            position: The candidate's place among those evaluated in that iteration,
                from 0.
            candidate: The evaluated candidate. It has to be read-only, because the
                record keeps it and not a copy.
            value: The objective value.

        Returns:
            The new record.

        Raises:
            ContractError: If the candidate can be changed or is empty, or a number is
                not finite. Nothing is stored then.
        """
        if (
            candidate.flags.writeable
            or candidate.ndim != 1
            or not candidate.size
            or not np.isfinite(candidate).all()
            or not is_finite_number(value)
        ):
            raise ContractError(
                IssueCode.INTERNAL_CONTRACT_ERROR,
                "only a read-only candidate and its finite value can be stored, not "
                f"{candidate!r} and {value!r}",
            )
        record = MeasurementRecord(
            evaluation_id=len(self._records) + 1,
            iteration=iteration,
            batch_position=position,
            candidate=candidate,
            objective=float(value),
            # The only place where the objective direction is applied.
            fitness=_FITNESS_SIGNS[self.direction] * float(value),
        )
        self._records.append(record)
        return record

    def view(self) -> ArchiveView:
        """Copy all measurements into arrays, for the components that learn from them.

        Returns:
            A read-only view, which later measurements do not change.
        """
        return ArchiveView(
            X=np.array([r.candidate for r in self._records], dtype=np.float64),
            fitness=np.array([r.fitness for r in self._records], dtype=np.float64),
            evaluation_ids=np.array(
                [r.evaluation_id for r in self._records], dtype=np.int64
            ),
        )

    @property
    def records(self) -> tuple[MeasurementRecord, ...]:
        """All measurements, in the order they were made."""
        return tuple(self._records)

    @property
    def count(self) -> int:
        """The number of measurements."""
        return len(self._records)

    @property
    def best(self) -> MeasurementRecord | None:
        """The measurement with the lowest fitness; ties go to the earlier one."""
        return min(
            self._records, key=lambda r: (r.fitness, r.evaluation_id), default=None
        )
