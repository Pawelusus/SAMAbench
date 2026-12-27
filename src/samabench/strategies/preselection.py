"""The preselection strategy: many candidates are proposed, and few are evaluated."""

import numpy as np

from samabench.core.constants import TellRule
from samabench.core.strategy import (
    GenerationView,
    OptimizerDeclarations,
    RunState,
    Selection,
)
from samabench.errors import ConfigurationError, IssueCode
from samabench.registry.builtins import strategies


class Preselection:
    """Lets the optimizer propose more candidates than usual, and evaluates the best.

    The surrogate decides which ones these are. The optimizer is told only about the
    evaluated candidates, so it never sees a prediction.

    Args:
        screening_factor: How many times as many candidates the optimizer proposes as it
            would on its own, at least 1.
        evaluations_per_iteration: The number of candidates to evaluate, at least 1.
    """

    identity = "preselection"
    uses_surrogate = True
    max_prediction_generations = 0

    def __init__(self, screening_factor: int, evaluations_per_iteration: int) -> None:
        self._factor = screening_factor
        self._evaluations = evaluations_per_iteration

    def ask_count(self, batch_size: int) -> tuple[int | None, bool]:
        """Ask for several times as many candidates as usual.

        Args:
            batch_size: Candidates the optimizer proposes when it is given no count.

        Returns:
            The count and ``True``: with fewer candidates, there would be less to select
            from than the config says.
        """
        return self._factor * batch_size, True

    def check(self, declarations: OptimizerDeclarations) -> None:
        """Refuse an optimizer that proposes fewer candidates than are evaluated.

        Args:
            declarations: What is known about the optimizer.

        Raises:
            ConfigurationError: If it does.
        """
        if self._evaluations > declarations.rows_per_ask:
            raise ConfigurationError(
                IssueCode.INCOMPATIBLE_COMPONENTS,
                f"the strategy evaluates {self._evaluations} candidates per iteration, "
                f"but the optimizer proposes only {declarations.rows_per_ask}",
            )

    def required_evaluations(self, state: RunState) -> int:
        """Ask for the same number of evaluations in every iteration.

        Args:
            state: The state of the run before the next iteration.
        """
        return self._evaluations

    def select(self, view: GenerationView) -> Selection:
        """Select the rows with the lowest predicted fitness.

        Of equally good ones, those that were proposed first are selected.

        Args:
            view: The generation to choose from.
        """
        assert view.predictions is not None  # the strategy says it uses a surrogate
        order = np.argsort(view.predictions, kind="stable")
        return Selection(order[: self._evaluations], TellRule.EVALUATED_ONLY)


@strategies.register(
    "preselection", example={"screening_factor": 2, "evaluations_per_iteration": 2}
)
def create_preselection(
    *, screening_factor: int, evaluations_per_iteration: int
) -> Preselection:
    """Build ``preselection``.

    Args:
        screening_factor: How many times as many candidates the optimizer proposes as it
            would on its own, at least 1.
        evaluations_per_iteration: The number of candidates to evaluate, at least 1.

    Raises:
        ValueError: If a number is below 1.
    """
    if screening_factor < 1:
        raise ValueError("screening_factor must be at least 1")
    if evaluations_per_iteration < 1:
        raise ValueError("evaluations_per_iteration must be at least 1")
    return Preselection(screening_factor, evaluations_per_iteration)
