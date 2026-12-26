"""Archive management that selects the best measurements."""

from dataclasses import dataclass

import numpy as np

from samabench.core.archive_management import TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import archive_managements


@dataclass(frozen=True, slots=True)
class BestMeasured:
    """Selects the measurements with the lowest fitness.

    Args:
        max_size: The most measurements to select.
    """

    max_size: int

    def maximum_rows(self, budget: int) -> int:
        """Say how many measurements are selected at most.

        Args:
            budget: The evaluation budget of the run, which is not used here.
        """
        return self.max_size

    def select(
        self, view: ArchiveView, *, space: SearchSpace, reference: FloatMatrix | None
    ) -> TrainingData:
        """Select measurements for the next fit.

        Args:
            view: All measurements made so far.
            space: The run's search space, which is not used here.
            reference: The candidates to predict next, which are not used here.

        Returns:
            The best measurements, the best one first. Of two equally good ones, the older
            one comes first.
        """
        best = np.argsort(view.fitness, kind="stable")[: self.max_size]
        return TrainingData(view.X[best], view.fitness[best], view.evaluation_ids[best])


@archive_managements.register("best_measured", example={"max_size": 10})
def create_best_measured(*, max_size: int) -> BestMeasured:
    """Build ``best_measured``.

    Args:
        max_size: The most measurements to select, at least 1.

    Raises:
        ValueError: If ``max_size`` is below 1.
    """
    if max_size < 1:
        raise ValueError("max_size must be at least 1")
    return BestMeasured(max_size)
