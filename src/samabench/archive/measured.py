"""The measured archive: every measurement of one run."""

from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Measurement:
    """The stored record of one objective evaluation."""

    evaluation_id: int
    iteration: int
    batch_position: int
    candidate: tuple[float, ...]
    objective: float


@dataclass
class MeasuredArchive:
    """The append-only store of all measurements of one run."""

    _records: list[Measurement] = field(default_factory=list)

    def append_batch(
        self,
        iteration: int,
        candidates: Sequence[Sequence[float]],
        values: Sequence[float],
    ) -> tuple[Measurement, ...]:
        """Store one batch of objective values and return its new measurements."""
        if len(candidates) != len(values):
            raise ValueError("candidate/value mismatch")
        result = []
        for pos, (candidate, value) in enumerate(zip(candidates, values, strict=True)):
            record = Measurement(
                len(self._records) + 1, iteration, pos, tuple(candidate), float(value)
            )
            self._records.append(record)
            result.append(record)
        return tuple(result)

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
        """The measurement with the lowest objective value; ties go to the earlier one."""
        return min(
            self._records, key=lambda r: (r.objective, r.evaluation_id), default=None
        )
