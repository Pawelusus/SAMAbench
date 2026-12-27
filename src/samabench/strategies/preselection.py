"""The preselection strategy: many candidates are proposed, and few are evaluated."""

from enum import StrEnum

import numpy as np

from samabench.core.arrays import FloatVector, IntVector
from samabench.core.constants import TellRule
from samabench.core.strategy import (
    GenerationView,
    OptimizerDeclarations,
    RunState,
    Selection,
)
from samabench.errors import ConfigurationError, IssueCode
from samabench.registry.builtins import strategies


class PreselectionScope(StrEnum):
    """Among which candidates the best ones are selected.

    ``GLOBAL`` compares all candidates of a generation. ``PER_GROUP`` compares only
    those that the optimizer puts into the same group.
    """

    GLOBAL = "global"
    PER_GROUP = "per_group"


class Preselection:
    """Lets the optimizer propose more candidates than usual, and evaluates the best.

    The surrogate decides which ones these are. The optimizer is told only about the
    evaluated candidates, so it never sees a prediction.

    Args:
        screening_factor: How many times as many candidates the optimizer proposes as it
            would on its own, at least 1.
        evaluations_per_iteration: The number of candidates to evaluate, at least 1, or
            ``None`` to select within the optimizer's groups, which decide the number.
    """

    identity = "preselection"
    uses_surrogate = True
    accepts_scores = True
    max_prediction_generations = 0

    def __init__(
        self, screening_factor: int, evaluations_per_iteration: int | None
    ) -> None:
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
        """Refuse an optimizer without groups or with too few candidates.

        Args:
            declarations: What is known about the optimizer.

        Raises:
            ConfigurationError: If the strategy needs groups and there are none, or if it
                evaluates more candidates than the optimizer proposes.
        """
        if self._evaluations is None:
            if declarations.group_quota_total is None:
                raise ConfigurationError(
                    IssueCode.INCOMPATIBLE_COMPONENTS,
                    "the strategy selects within groups of candidates, but the optimizer "
                    "does not group its candidates",
                )
        elif self._evaluations > declarations.rows_per_ask:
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
        if self._evaluations is not None:
            return self._evaluations
        total = state.declarations.group_quota_total
        assert total is not None  # the check before the run made sure of it
        return total

    def select(self, view: GenerationView) -> Selection:
        """Select the rows with the lowest predicted fitness, of all or of each group.

        Of equally good ones, those that were proposed first are selected.

        Args:
            view: The generation to choose from.
        """
        assert view.predictions is not None  # the strategy says it uses a surrogate
        if self._evaluations is None:
            assert view.groups is not None  # the check before the run made sure of it
            best = _best_of_each_group(view.predictions, *view.groups)
        else:
            best = np.argsort(view.predictions, kind="stable")[: self._evaluations]
        return Selection(best, TellRule.EVALUATED_ONLY)


def _best_of_each_group(
    predictions: FloatVector, groups: IntVector, quotas: IntVector
) -> IntVector:
    """Find the rows with the lowest predictions within each group.

    Args:
        predictions: The predicted fitness of each row.
        groups: The group number of each row.
        quotas: How many rows to select from each group.

    Returns:
        Their positions. Of equally good rows, the first ones are selected.
    """
    order = np.lexsort((predictions, groups))  # by group, then by prediction
    sorted_groups = groups[order]
    group_starts = np.searchsorted(sorted_groups, sorted_groups)
    rank_in_group = np.arange(len(order)) - group_starts
    return order[rank_in_group < quotas[sorted_groups]]


@strategies.register(
    "preselection",
    example={
        "screening_factor": 2,
        "selection": "global",
        "evaluations_per_iteration": 2,
    },
)
def create_preselection(
    *,
    screening_factor: int,
    selection: PreselectionScope,
    evaluations_per_iteration: int | None = None,
) -> Preselection:
    """Build ``preselection``.

    Args:
        screening_factor: How many times as many candidates the optimizer proposes as it
            would on its own, at least 1.
        selection: Whether to select the best of all candidates or of each group.
        evaluations_per_iteration: The number of candidates to evaluate, at least 1. It
            is needed to select from all candidates. For groups, the optimizer decides
            it.

    Raises:
        ValueError: If a number is below 1, or if ``evaluations_per_iteration`` is
            missing or given where it is not used.
    """
    if screening_factor < 1:
        raise ValueError("screening_factor must be at least 1")
    if selection is PreselectionScope.PER_GROUP:
        if evaluations_per_iteration is not None:
            raise ValueError(
                "evaluations_per_iteration cannot be set for the selection 'per_group', "
                "because the optimizer's groups decide it"
            )
    elif evaluations_per_iteration is None:
        raise ValueError(
            "evaluations_per_iteration is needed for the selection 'global'"
        )
    elif evaluations_per_iteration < 1:
        raise ValueError("evaluations_per_iteration must be at least 1")
    return Preselection(screening_factor, evaluations_per_iteration)
