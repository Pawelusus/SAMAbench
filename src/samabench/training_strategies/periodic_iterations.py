"""A training strategy that counts iterations."""

from dataclasses import dataclass

from samabench.core.constants import SurrogateUpdateReason
from samabench.core.training import TrainingState, UpdateDecision
from samabench.registry.builtins import training_strategies


@dataclass(frozen=True, slots=True)
class PeriodicIterations:
    """Asks for a fit after a number of iterations, if there are new measurements.

    Args:
        every: The number of iterations between two fits.
    """

    every: int

    def decide(self, state: TrainingState) -> UpdateDecision:
        """Decide whether a fit is due.

        Args:
            state: The progress of the run and of the surrogate.
        """
        if not state.is_fitted:
            return UpdateDecision(True, SurrogateUpdateReason.INITIALIZATION)
        due = state.iterations_since_update >= self.every
        if due and state.measurements_since_update > 0:
            return UpdateDecision(True, SurrogateUpdateReason.PERIODIC)
        return UpdateDecision(False)


@training_strategies.register("periodic_iterations", example={"every": 5})
def create_periodic_iterations(*, every: int) -> PeriodicIterations:
    """Build ``periodic_iterations``.

    Args:
        every: The number of iterations between two fits, at least 1.

    Raises:
        ValueError: If ``every`` is below 1.
    """
    if every < 1:
        raise ValueError("every must be at least 1")
    return PeriodicIterations(every)
