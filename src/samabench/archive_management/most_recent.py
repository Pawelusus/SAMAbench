"""Archive management that selects the newest measurements."""

from dataclasses import dataclass

from samabench.core.archive_management import TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import archive_managements


@dataclass(frozen=True, slots=True)
class MostRecent:
    """Selects the measurements that were made last.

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
            The newest measurements, in the order they were made.
        """
        newest = slice(-self.max_size, None)
        return TrainingData(
            view.X[newest], view.fitness[newest], view.evaluation_ids[newest]
        )


@archive_managements.register("most_recent", example={"max_size": 10})
def create_most_recent(*, max_size: int) -> MostRecent:
    """Build ``most_recent``.

    Args:
        max_size: The most measurements to select, at least 1.

    Raises:
        ValueError: If ``max_size`` is below 1.
    """
    if max_size < 1:
        raise ValueError("max_size must be at least 1")
    return MostRecent(max_size)
