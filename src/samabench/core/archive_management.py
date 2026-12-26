"""What archive management offers to a run, and what it returns."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import (
    FloatMatrix,
    FloatVector,
    IntVector,
    float_matrix,
    float_vector,
    int_vector,
)
from samabench.core.search_space import SearchSpace
from samabench.errors import ContractError, IssueCode


@dataclass(frozen=True, slots=True, eq=False)
class TrainingData:
    """The measurements selected for one fit of the surrogate.

    The arrays are copied and made read-only.

    Args:
        X: The candidates, one per row.
        fitness: The fitness of each candidate; lower is better.
        evaluation_ids: The number of each measurement within the run.

    Raises:
        ContractError: If the arrays differ in length, one does not hold numbers, or a
            measurement appears twice.
    """

    X: FloatMatrix
    fitness: FloatVector
    evaluation_ids: IntVector

    def __post_init__(self) -> None:
        X = float_matrix(self.X, "the selected candidates")
        fitness = float_vector(self.fitness, "the selected fitness", size=len(X))
        ids = int_vector(self.evaluation_ids, "the selected numbers", size=len(X))
        if len(np.unique(ids)) != len(ids):
            raise ContractError(
                IssueCode.INTERNAL_CONTRACT_ERROR,
                f"a measurement was selected twice: {ids.tolist()}",
            )
        # The class is frozen, so that nothing else can replace an array.
        object.__setattr__(self, "X", X)
        object.__setattr__(self, "fitness", fitness)
        object.__setattr__(self, "evaluation_ids", ids)


class ArchiveManagement(Protocol):
    """Selects the measurements that the surrogate is fitted to."""

    def maximum_rows(self, budget: int) -> int:
        """Say how many measurements are selected at most.

        Args:
            budget: The evaluation budget of the run.
        """

    def select(
        self, view: ArchiveView, *, space: SearchSpace, reference: FloatMatrix | None
    ) -> TrainingData:
        """Select measurements for the next fit.

        Args:
            view: All measurements made so far.
            space: The run's search space.
            reference: The candidates that the surrogate has to predict next, or
                ``None`` if they are not known.

        Returns:
            As many different measurements as ``maximum_rows`` says, or all of them if
            there are fewer.
        """
