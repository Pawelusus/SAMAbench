"""The Sphere problem: the sum of squared coordinates."""

from math import fsum

from samabench.core.arrays import FloatMatrix
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems


class Sphere:
    """Minimizes the sum of squares; the optimum is 0 at the origin."""

    identity = "sphere"
    objective_direction = ObjectiveDirection.MINIMIZE

    def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
        """Calculate the sum of squares of candidates.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        return tuple(fsum(x * x for x in row) for row in X)


@problems.register("sphere", example={})
def create_sphere() -> Sphere:
    """Build ``sphere``."""
    return Sphere()
