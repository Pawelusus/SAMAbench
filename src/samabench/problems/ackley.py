"""The Ackley problem: a wavy, almost flat area with a steep hole in it."""

from dataclasses import dataclass
from math import cos, e, exp, fsum, pi, sqrt

from samabench.core.arrays import FloatMatrix
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems


@dataclass(frozen=True, slots=True)
class Ackley:
    """Minimizes a function with many shallow waves; the optimum is 0 at the origin.

    Far from the origin, the function is nearly flat apart from the waves. Close to it,
    it falls steeply.

    Args:
        dimension: The number of variables, at least 1.

    Raises:
        ValueError: If ``dimension`` is below 1.
    """

    dimension: int
    identity = "ackley"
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
        """Calculate the values of candidates.

        A value depends on two means over the variables: that of the squares ``x**2``
        and that of the waves ``cos(2 * pi * x)``.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        values = []
        for row in X:
            squares = fsum(x * x for x in row) / self.dimension
            waves = fsum(cos(2 * pi * x) for x in row) / self.dimension
            # Written like this, the value is exactly 0 at the origin.
            values.append(20 * (1 - exp(-0.2 * sqrt(squares))) + (e - exp(waves)))
        return tuple(values)


@problems.register("ackley", example={"dimension": 2})
def create_ackley(*, dimension: int) -> Ackley:
    """Build ``ackley``.

    Args:
        dimension: The number of variables, at least 1.

    Raises:
        ValueError: If ``dimension`` is below 1.
    """
    return Ackley(dimension)
