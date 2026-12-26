"""What a training strategy offers to a run, and what it is given."""

from dataclasses import dataclass
from typing import Protocol

from samabench.core.constants import SurrogateUpdateReason


@dataclass(frozen=True, slots=True)
class TrainingState:
    """What a training strategy knows when it decides.

    Args:
        completed_iterations: Iterations the run has completed.
        objective_evaluations: Objective evaluations the run has made.
        measurements_since_update: Measurements made since the last fit.
        iterations_since_update: Iterations completed since the last fit.
        update_count: Fits done so far.
        is_fitted: Whether the surrogate has been fitted at least once.
        current_context_size: The measurements that a surrogate which learns in context
            holds now, or 0 for any other surrogate.
    """

    completed_iterations: int
    objective_evaluations: int
    measurements_since_update: int
    iterations_since_update: int
    update_count: int
    is_fitted: bool
    current_context_size: int


@dataclass(frozen=True, slots=True)
class UpdateDecision:
    """Whether the surrogate is fitted now.

    Args:
        should_update: Whether a fit is due.
        reason: Why it is due, or ``None`` if it is not.

    Raises:
        ValueError: If there is a fit without a reason, or a reason without a fit.
    """

    should_update: bool
    reason: SurrogateUpdateReason | None = None

    def __post_init__(self) -> None:
        if self.should_update != (self.reason is not None):
            raise ValueError("a decision needs a reason exactly if a fit is due")


class TrainingStrategy(Protocol):
    """Decides when the surrogate is fitted again."""

    def decide(self, state: TrainingState) -> UpdateDecision:
        """Decide whether a fit is due.

        A run asks once per iteration, before the first prediction. As long as the
        surrogate has never been fitted, a fit has to be due.

        Args:
            state: The progress of the run and of the surrogate.
        """
