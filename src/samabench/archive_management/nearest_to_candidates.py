"""Archive management that selects measurements close to the new candidates."""

from dataclasses import dataclass

import numpy as np

from samabench.core.archive_management import TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import archive_managements


@dataclass(frozen=True, slots=True)
class NearestToCandidates:
    """Selects the measurements closest to the candidates that are predicted next.

    The distance of a measurement is the one to its nearest candidate.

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
            space: The run's search space, which measures the distances.
            reference: The candidates to predict next, at least one.

        Returns:
            The closest measurements, the closest one first. Of two equally close ones,
            the older one comes first.

        Raises:
            ValueError: If there are no candidates to compare with.
        """
        if reference is None or len(reference) == 0:
            raise ValueError("there are no candidates to compare the measurements with")
        distances = space.pairwise_distance(view.X, reference).min(axis=1)
        nearest = np.argsort(distances, kind="stable")[: self.max_size]
        return TrainingData(
            view.X[nearest], view.fitness[nearest], view.evaluation_ids[nearest]
        )


@archive_managements.register("nearest_to_candidates", example={"max_size": 10})
def create_nearest_to_candidates(*, max_size: int) -> NearestToCandidates:
    """Build ``nearest_to_candidates``.

    Args:
        max_size: The most measurements to select, at least 1.

    Raises:
        ValueError: If ``max_size`` is below 1.
    """
    if max_size < 1:
        raise ValueError("max_size must be at least 1")
    return NearestToCandidates(max_size)
