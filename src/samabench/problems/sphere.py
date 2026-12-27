"""The Sphere problem: the sum of squared coordinates."""

from dataclasses import dataclass
from math import fsum

from samabench.core.arrays import FloatMatrix
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems


@dataclass(frozen=True, slots=True)
class Sphere:
    """Minimizes the sum of squares; the optimum is 0 at the origin.

    Args:
        dimension: The number of variables, at least 1.

    Raises:
        ValueError: If ``dimension`` is below 1.
    """

    dimension: int
    identity = "sphere"
    objective_direction = ObjectiveDirection.MINIMIZE
    space_replaceable = True

    def __post_init__(self) -> None:
        if self.dimension < 1:
            raise ValueError("dimension must be at least 1")

    @property
    def default_space(self) -> ComponentConfig:
        """Every variable between -3 and 7, so the optimum is not in the middle."""
        return ComponentConfig(
            "continuous_space",
            {"lower": [-3.0] * self.dimension, "upper": [7.0] * self.dimension},
        )

    def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
        """Calculate the sum of squares of candidates.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        return tuple(fsum(x * x for x in row) for row in X)


@problems.register("sphere", example={"dimension": 2})
def create_sphere(*, dimension: int) -> Sphere:
    """Build ``sphere``.

    Args:
        dimension: The number of variables, at least 1.

    Raises:
        ValueError: If ``dimension`` is below 1.
    """
    return Sphere(dimension)
