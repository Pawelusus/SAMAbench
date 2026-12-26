"""A training strategy that counts objective evaluations."""

from dataclasses import dataclass

from samabench.core.constants import SurrogateUpdateReason
from samabench.core.training import TrainingState, UpdateDecision
from samabench.registry.builtins import training_strategies


@dataclass(frozen=True, slots=True)
class PeriodicEvaluations:
    """Asks for a fit after a number of new measurements.

    Args:
        every: The number of measurements between two fits.
    """

    every: int

    def decide(self, state: TrainingState) -> UpdateDecision:
        """Decide whether a fit is due.

        Args:
            state: The progress of the run and of the surrogate.
        """
        if not state.is_fitted:
            return UpdateDecision(True, SurrogateUpdateReason.INITIALIZATION)
        if state.measurements_since_update >= self.every:
            return UpdateDecision(True, SurrogateUpdateReason.PERIODIC)
        return UpdateDecision(False)


@training_strategies.register("periodic_evaluations", example={"every": 10})
def create_periodic_evaluations(*, every: int) -> PeriodicEvaluations:
    """Build ``periodic_evaluations``.

    Args:
        every: The number of measurements between two fits, at least 1.

    Raises:
        ValueError: If ``every`` is below 1.
    """
    if every < 1:
        raise ValueError("every must be at least 1")
    return PeriodicEvaluations(every)
