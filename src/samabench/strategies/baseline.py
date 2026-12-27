"""The baseline strategy: no surrogate, and every candidate is evaluated."""

import numpy as np

from samabench.core.constants import TellRule
from samabench.core.strategy import (
    GenerationView,
    OptimizerDeclarations,
    RunState,
    Selection,
)
from samabench.registry.builtins import strategies


class Baseline:
    """Gives every proposed candidate an objective evaluation.

    Runs with a surrogate are compared against this strategy.
    """

    identity = "baseline"
    uses_surrogate = False
    accepts_scores = False
    max_prediction_generations = 0

    def ask_count(self, batch_size: int) -> tuple[int | None, bool]:
        """Leave the number of candidates to the optimizer.

        Args:
            batch_size: Candidates the optimizer proposes when it is given no count.

        Returns:
            ``None`` and ``False``: no count of its own, and any other is fine.
        """
        return None, False

    def check(self, declarations: OptimizerDeclarations) -> None:
        """Accept every optimizer.

        Args:
            declarations: What is known about the optimizer.
        """

    def required_evaluations(self, state: RunState) -> int:
        """Ask for one objective evaluation per proposed candidate.

        Args:
            state: The state of the run before the next iteration.
        """
        return state.declarations.rows_per_ask

    def select(self, view: GenerationView) -> Selection:
        """Select every row.

        Args:
            view: The generation to choose from.
        """
        return Selection(np.arange(len(view.rows)), TellRule.ALL_ROWS)


@strategies.register("baseline", example={})
def create_baseline() -> Baseline:
    """Build ``baseline``."""
    return Baseline()
