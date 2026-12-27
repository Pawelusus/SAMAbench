"""What a model-management strategy offers to a run, and what it is given."""

from dataclasses import dataclass
from typing import Protocol

from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatMatrix, FloatVector, IntVector
from samabench.core.constants import TellRule


@dataclass(frozen=True, slots=True)
class OptimizerDeclarations:
    """What a strategy may know about the run's optimizer.

    Args:
        batch_size: Candidates the optimizer proposes when it is given no count.
        rows_per_ask: Candidates in each generation of this run.
        group_quota_total: The sum of all group quotas, or ``None`` if the optimizer
            does not group its candidates.
    """

    batch_size: int
    rows_per_ask: int
    group_quota_total: int | None


@dataclass(frozen=True, slots=True, eq=False)
class RunState:
    """The state of a run before its next iteration.

    Args:
        iteration: The number of the next iteration.
        remaining_budget: Objective evaluations the run may still make.
        declarations: What is known about the optimizer.
        archive_view: All measurements made so far.
    """

    iteration: int
    remaining_budget: int
    declarations: OptimizerDeclarations
    archive_view: ArchiveView


@dataclass(frozen=True, slots=True, eq=False)
class GenerationView:
    """One generation of candidates, from which a strategy selects.

    Args:
        iteration: The number of the current iteration.
        generation: The number of the generation within the iteration, from 1.
        rows: The proposed candidates, one per row.
        predictions: The predicted fitness of each row, or ``None`` without a surrogate.
            For a classification surrogate, it is the score of each row times -1, so only
            the order counts. Lower is better in both cases.
        groups: The group number of each row and the quota of each group, or ``None`` if
            the optimizer does not group its candidates.
        remaining_budget: Objective evaluations the run may still make.
        archive_view: All measurements made so far.
    """

    iteration: int
    generation: int
    rows: FloatMatrix
    predictions: FloatVector | None
    groups: tuple[IntVector, IntVector] | None
    remaining_budget: int
    archive_view: ArchiveView


@dataclass(frozen=True, slots=True, eq=False)
class Selection:
    """What a strategy decided for one generation.

    Args:
        evaluate: The positions of the rows that receive an objective evaluation, from
            0. It is empty for a generation that receives only predictions.
        tell: Which rows the optimizer is told about.
    """

    evaluate: IntVector
    tell: TellRule


class ModelManagementStrategy(Protocol):
    """Decides which proposed candidates receive an objective evaluation.

    A strategy is only a rule: it never calls the optimizer, surrogate or problem.
    """

    @property
    def identity(self) -> str:
        """The registered name."""

    @property
    def uses_surrogate(self) -> bool:
        """Whether the strategy needs predictions."""

    @property
    def accepts_scores(self) -> bool:
        """Whether the order of the predictions is all the strategy needs.

        It can then work with a classification surrogate. The optimizer must not be told
        any prediction.
        """

    @property
    def max_prediction_generations(self) -> int:
        """How many generations of an iteration may receive only predictions."""

    def ask_count(self, batch_size: int) -> tuple[int | None, bool]:
        """Say how many candidates each generation should have.

        Args:
            batch_size: Candidates the optimizer proposes when it is given no count.

        Returns:
            The count, or ``None`` for the optimizer's ``batch_size``, and whether the
            strategy cannot work with any other count.
        """

    def check(self, declarations: OptimizerDeclarations) -> None:
        """Refuse an optimizer the strategy cannot work with.

        Args:
            declarations: What is known about the optimizer.

        Raises:
            ConfigurationError: With the code ``INCOMPATIBLE_COMPONENTS`` and the
                reason. The names of both components are added to it.
        """

    def required_evaluations(self, state: RunState) -> int:
        """Say how many objective evaluations the next iteration needs.

        Args:
            state: The state of the run before that iteration.

        Returns:
            The number of evaluations, at least 1.
        """

    def select(self, view: GenerationView) -> Selection:
        """Choose the rows to evaluate and what the optimizer is told.

        Args:
            view: The generation to choose from.
        """
