"""The Rosenbrock problem: a long, curved valley."""

from dataclasses import dataclass
from itertools import pairwise
from math import fsum

from samabench.core.arrays import FloatMatrix
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems


@dataclass(frozen=True, slots=True)
class Rosenbrock:
    """Minimizes a function with a curved valley; the optimum is 0 where all are 1.

    The valley is easy to find, but it falls only slowly towards the optimum. The best
    value of each variable depends on its neighbours.

    Args:
        dimension: The number of variables, at least 2.

    Raises:
        ValueError: If ``dimension`` is below 2.
    """

    dimension: int
    identity = "rosenbrock"
    objective_direction = ObjectiveDirection.MINIMIZE
    space_replaceable = True

    def __post_init__(self) -> None:
        if self.dimension < 2:
            raise ValueError("dimension must be at least 2")

    @property
    def default_space(self) -> ComponentConfig:
        """Every variable between -5 and 10."""
        return ComponentConfig(
            "continuous_space",
            {"lower": [-5.0] * self.dimension, "upper": [10.0] * self.dimension},
        )

    def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
        """Add up ``100 * (y - x**2)**2 + (1 - x)**2`` over all pairs of neighbours.

        ``x`` is a variable and ``y`` the one after it.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        return tuple(
            fsum(100 * (y - x * x) ** 2 + (1 - x) ** 2 for x, y in pairwise(row))
            for row in X
        )


@problems.register("rosenbrock", example={"dimension": 2})
def create_rosenbrock(*, dimension: int) -> Rosenbrock:
    """Build ``rosenbrock``.

    Args:
        dimension: The number of variables, at least 2.

    Raises:
        ValueError: If ``dimension`` is below 2.
    """
    return Rosenbrock(dimension)
