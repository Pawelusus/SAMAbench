"""The read-only view of the measured archive."""

from dataclasses import dataclass

from samabench.core.arrays import FloatMatrix, FloatVector, IntVector, read_only


@dataclass(frozen=True, slots=True, eq=False)
class ArchiveView:
    """All measurements made so far, in the order they were made.

    The view makes its arrays read-only.

    Args:
        X: The measured candidates, one per row.
        fitness: The fitness of each candidate; lower is better.
        evaluation_ids: The number of each measurement within the run, from 1.
    """

    X: FloatMatrix
    fitness: FloatVector
    evaluation_ids: IntVector

    def __post_init__(self) -> None:
        for array in (self.X, self.fitness, self.evaluation_ids):
            read_only(array)
