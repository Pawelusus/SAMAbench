"""Random search: every candidate is drawn uniformly from the search space."""

from dataclasses import dataclass

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.optimizer import OptimizerBase
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import optimizers


@dataclass
class RandomSearch(OptimizerBase):
    """Proposes uniform random candidates and ignores the fitness it is told.

    Args:
        space: The search space to draw candidates from.
        rng: The source of random numbers.
        batch_size: The number of candidates in a proposal of the usual size, at least 1.
        evaluations_seen: The number of candidates told so far. ``tell`` counts them.

    Raises:
        ValueError: If ``batch_size`` is not a positive integer.
    """

    space: SearchSpace
    rng: np.random.Generator
    batch_size: int = 1
    evaluations_seen: int = 0
    identity = "random_search"
    minimum_initial_points = 1

    def __post_init__(self) -> None:
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

    def accepts_ask_count(self, count: int) -> bool:
        """Accept any number of candidates.

        Args:
            count: The number of candidates, at least 1.
        """
        return count >= 1

    def ask(self, count: int | None = None) -> FloatMatrix:
        """Draw new candidates.

        Args:
            count: The number of candidates, or ``None`` for ``batch_size``.

        Returns:
            One candidate per row, all inside the search space.
        """
        return self.space.sample(self.rng, self.batch_size if count is None else count)

    def tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
        """Count the told candidates.

        Args:
            candidates: One candidate per row.
            fitness: The fitness of each candidate; lower is better.

        Raises:
            ValueError: If the two differ in length.
        """
        if len(candidates) != len(fitness):
            raise ValueError("candidates and fitness must align")
        self.evaluations_seen += len(candidates)

    def diagnostics(self) -> dict[str, object]:
        """Describe the optimizer's state for the output files.

        Returns:
            Values by name, which JSON can hold.
        """
        return {
            "kind": "diagnostic_only_non_resumable",
            "evaluations_seen": self.evaluations_seen,
            "batch_size": self.batch_size,
        }


@optimizers.register("random_search", example={"batch_size": 2})
def create_random_search(
    *, space: SearchSpace, rng: np.random.Generator, batch_size: int = 1
) -> RandomSearch:
    """Build ``random_search``.

    Args:
        space: The search space to draw candidates from.
        rng: The source of random numbers.
        batch_size: The number of candidates in each proposal, at least 1.

    Raises:
        ValueError: If ``batch_size`` is not a positive integer.
    """
    return RandomSearch(space=space, rng=rng, batch_size=batch_size)
