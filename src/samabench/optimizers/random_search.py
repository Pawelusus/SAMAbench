"""Random search: every candidate is drawn uniformly from the search space."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from samabench.spaces.continuous import ContinuousBox


@dataclass
class RandomSearch:
    """Proposes uniform random candidates and ignores the fitness it is told."""

    space: ContinuousBox
    rng: np.random.Generator
    batch_size: int = 1
    evaluations_seen: int = 0
    identity = "random_search"

    def __post_init__(self) -> None:
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

    def ask(self) -> tuple[tuple[float, ...], ...]:
        """Propose ``batch_size`` candidates."""
        return tuple(self.space.sample(self.rng) for _ in range(self.batch_size))

    def tell(
        self, candidates: Sequence[Sequence[float]], fitness: Sequence[float]
    ) -> None:
        """Count the told candidates."""
        if len(candidates) != len(fitness):
            raise ValueError("candidates and fitness must align")
        self.evaluations_seen += len(candidates)

    def diagnostics(self) -> dict[str, object]:
        """Describe the optimizer's state for the output files."""
        return {
            "kind": "diagnostic_only_non_resumable",
            "evaluations_seen": self.evaluations_seen,
            "batch_size": self.batch_size,
        }


def create_random_search(
    *, space: ContinuousBox, rng: np.random.Generator, batch_size: int = 1
) -> RandomSearch:
    """Build ``random_search``."""
    return RandomSearch(space=space, rng=rng, batch_size=batch_size)
