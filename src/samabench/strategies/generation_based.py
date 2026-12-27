"""The generation-based strategy: only one in several generations is evaluated."""

import numpy as np

from samabench.core.constants import TellRule
from samabench.core.strategy import (
    GenerationView,
    OptimizerDeclarations,
    RunState,
    Selection,
)
from samabench.registry.builtins import strategies


class GenerationBased:
    """Lets the optimizer work with predictions, and evaluates every few generations.

    All candidates of such a generation are evaluated. Those of the generations between
    them receive only predictions, and the optimizer is told these.

    Args:
        controlled_every: One in this many generations is evaluated, at least 1.
    """

    identity = "generation_based"
    uses_surrogate = True
    accepts_scores = False

    def __init__(self, controlled_every: int) -> None:
        self.max_prediction_generations = controlled_every - 1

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
        """Ask for one evaluation per candidate of a single generation.

        Args:
            state: The state of the run before the next iteration.
        """
        return state.declarations.rows_per_ask

    def select(self, view: GenerationView) -> Selection:
        """Select every row of the iteration's last generation, and none before that.

        Args:
            view: The generation to choose from.
        """
        last = view.generation > self.max_prediction_generations
        return Selection(np.arange(len(view.rows) if last else 0), TellRule.ALL_ROWS)


@strategies.register("generation_based", example={"controlled_every": 3})
def create_generation_based(*, controlled_every: int) -> GenerationBased:
    """Build ``generation_based``.

    Args:
        controlled_every: One in this many generations is evaluated, at least 1.

    Raises:
        ValueError: If the number is below 1.
    """
    if controlled_every < 1:
        raise ValueError("controlled_every must be at least 1")
    return GenerationBased(controlled_every)
