"""The records a run keeps and writes, one JSON line each."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MeasurementRecord:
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
