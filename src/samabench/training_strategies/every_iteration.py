"""A training strategy that fits the surrogate in every iteration."""

from samabench.core.constants import SurrogateUpdateReason
from samabench.core.training import TrainingState, UpdateDecision
from samabench.registry.builtins import training_strategies


class EveryIteration:
    """Asks for a fit whenever there are new measurements."""

    def decide(self, state: TrainingState) -> UpdateDecision:
        """Decide whether a fit is due.

        Args:
            state: The progress of the run and of the surrogate.
        """
        if not state.is_fitted:
            return UpdateDecision(True, SurrogateUpdateReason.INITIALIZATION)
        if state.measurements_since_update > 0:
            return UpdateDecision(True, SurrogateUpdateReason.EVERY_ITERATION)
        return UpdateDecision(False)


@training_strategies.register("every_iteration", example={})
def create_every_iteration() -> EveryIteration:
    """Build ``every_iteration``."""
    return EveryIteration()
