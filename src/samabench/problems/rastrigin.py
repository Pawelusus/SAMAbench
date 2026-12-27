"""The Rastrigin problem: a bowl covered with regular waves."""

from dataclasses import dataclass
from math import cos, fsum, pi

from samabench.core.arrays import FloatMatrix
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems


@dataclass(frozen=True, slots=True)
class Rastrigin:
    """Minimizes a sum of squares plus waves; the optimum is 0 at the origin.

    The waves have the length 1, so there is a local optimum near every point whose
    variables are whole numbers.

    Args:
        dimension: The number of variables, at least 1.

    Raises:
        ValueError: If ``dimension`` is below 1.
    """

    dimension: int
    identity = "rastrigin"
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
        """Add up ``x**2 + 10 * (1 - cos(2 * pi * x))`` over the variables.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        return tuple(fsum(x * x + 10 * (1 - cos(2 * pi * x)) for x in row) for row in X)


@problems.register("rastrigin", example={"dimension": 2})
def create_rastrigin(*, dimension: int) -> Rastrigin:
    """Build ``rastrigin``.

    Args:
        dimension: The number of variables, at least 1.

    Raises:
        ValueError: If ``dimension`` is below 1.
    """
    return Rastrigin(dimension)
