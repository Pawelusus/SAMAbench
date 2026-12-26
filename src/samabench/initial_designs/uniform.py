"""An initial design of independent uniform points."""

from dataclasses import dataclass

import numpy as np

from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import initial_designs


@dataclass(frozen=True, slots=True)
class Uniform:
    """Draws every candidate uniformly and independently of the others.

    Args:
        size: The number of candidates.
        rng: The source of random numbers.
    """

    size: int
    rng: np.random.Generator
    identity = "uniform"

    def generate(self, space: SearchSpace) -> FloatMatrix:
        """Choose the candidates.

        Args:
            space: The run's search space.

        Returns:
            One candidate per row, ``size`` rows, all inside the space.
        """
        return space.sample(self.rng, self.size)


@initial_designs.register("uniform", example={"size": 4})
def create_uniform(*, size: int, rng: np.random.Generator) -> Uniform:
    """Build ``uniform``.

    Args:
        size: The number of candidates, at least 1.
        rng: The source of random numbers, which the run supplies.

    Raises:
        ComponentError: If ``size`` is below 1.
    """
    if size < 1:
        raise ComponentError(
            IssueCode.INVALID_COMPONENT_PARAMETERS, "size must be at least 1"
        )
    return Uniform(size, rng)
