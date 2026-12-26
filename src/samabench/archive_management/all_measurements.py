"""Archive management that selects everything."""

from samabench.core.archive_management import TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import archive_managements


class AllMeasurements:
    """Selects every measurement made so far."""

    def maximum_rows(self, budget: int) -> int:
        """Say how many measurements are selected at most.

        Args:
            budget: The evaluation budget of the run.

        Returns:
            The budget, because no run has more measurements.
        """
        return budget

    def select(
        self, view: ArchiveView, *, space: SearchSpace, reference: FloatMatrix | None
    ) -> TrainingData:
        """Select measurements for the next fit.

        Args:
            view: All measurements made so far.
            space: The run's search space, which is not used here.
            reference: The candidates to predict next, which are not used here.

        Returns:
            All measurements, in the order they were made.
        """
        return TrainingData(view.X, view.fitness, view.evaluation_ids)


@archive_managements.register("all_measurements", example={})
def create_all_measurements() -> AllMeasurements:
    """Build ``all_measurements``."""
    return AllMeasurements()
