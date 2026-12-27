"""The individual-based strategy: only the most promising candidates are evaluated."""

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


class IndividualBased:
    """Evaluates the candidates of each generation that the surrogate thinks are best.

    The optimizer is told about all candidates: the measured fitness of the evaluated
    ones, and the predicted fitness of the others.

    Args:
        evaluations_per_iteration: The number of candidates to evaluate, at least 1.
    """

    identity = "individual_based"
    uses_surrogate = True
    max_prediction_generations = 0

    def __init__(self, evaluations_per_iteration: int) -> None:
        self._evaluations = evaluations_per_iteration

    def ask_count(self, batch_size: int) -> tuple[int | None, bool]:
        """Leave the number of candidates to the optimizer.

        Args:
            batch_size: Candidates the optimizer proposes when it is given no count.

        Returns:
            ``None`` and ``False``: no count of its own, and any other is fine.
        """
        return None, False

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
                f"the strategy {self.identity!r} evaluates {self._evaluations} "
                "candidates per iteration, but the optimizer proposes only "
                f"{declarations.rows_per_ask}",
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
        return Selection(order[: self._evaluations], TellRule.ALL_ROWS)


@strategies.register("individual_based", example={"evaluations_per_iteration": 2})
def create_individual_based(*, evaluations_per_iteration: int) -> IndividualBased:
    """Build ``individual_based``.

    Args:
        evaluations_per_iteration: The number of candidates to evaluate, at least 1.

    Raises:
        ValueError: If the number is below 1.
    """
    if evaluations_per_iteration < 1:
        raise ValueError("evaluations_per_iteration must be at least 1")
    return IndividualBased(evaluations_per_iteration)
