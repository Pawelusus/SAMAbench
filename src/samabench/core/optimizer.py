"""What an optimizer offers to a run, and a base class with defaults."""

from typing import Protocol

from samabench.core.arrays import FloatMatrix, FloatVector, IntVector
from samabench.core.search_space import SearchSpace


class Optimizer(Protocol):
    """A metaheuristic that proposes candidates and is told their fitness."""

    @property
    def identity(self) -> str:
        """The registered name."""

    @property
    def space(self) -> SearchSpace:
        """The run's search space: the same object that every component uses."""

    @property
    def batch_size(self) -> int:
        """The number of candidates ``ask`` proposes when it is given no count."""

    @property
    def minimum_initial_points(self) -> int:
        """The fewest initial-design candidates the optimizer has to be told."""

    def accepts_ask_count(self, count: int) -> bool:
        """Tell whether ``ask`` can propose a given number of candidates.

        Args:
            count: The number of candidates, at least 1.
        """

    def ask(self, count: int | None = None) -> FloatMatrix:
        """Propose the next generation of candidates.

        Args:
            count: The number of candidates, or ``None`` for ``batch_size``. Only a
                count that ``accepts_ask_count`` accepts is allowed.

        Returns:
            One candidate per row, all inside the search space.
        """

    def tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
        """Learn the fitness of candidates.

        Args:
            candidates: One candidate per row, all inside the search space. Some may
                never have been proposed by this optimizer, and proposed ones may be
                missing.
            fitness: One finite number per candidate; lower is better.
        """

    def diagnostics(self) -> dict[str, object]:
        """Describe the optimizer's state for the output files.

        Returns:
            Values by name, which JSON can hold.
        """

    @property
    def group_quota_total(self) -> int | None:
        """The sum of the quotas of all groups, or ``None`` without groups."""

    def candidate_groups(self) -> tuple[IntVector, IntVector]:
        """Tell which of the candidates proposed last belong together.

        Returns:
            The group number of each candidate, and how many candidates to select from
            each group.
        """


class OptimizerBase:
    """Defaults for an optimizer with a fixed batch size and no groups.

    A subclass has to set ``batch_size``.
    """

    batch_size: int
    group_quota_total: int | None = None

    def accepts_ask_count(self, count: int) -> bool:
        """Accept only ``batch_size``.

        Args:
            count: The number of candidates, at least 1.
        """
        return count == self.batch_size

    def candidate_groups(self) -> tuple[IntVector, IntVector]:
        """Refuse, because this optimizer has no groups.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError("this optimizer does not group its candidates")
