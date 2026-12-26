"""The Sphere problem: the sum of squared coordinates."""

from collections.abc import Sequence
from math import fsum

from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems


class Sphere:
    """Minimizes the sum of squares; the optimum is 0 at the origin."""

    identity = "sphere"
    objective_direction = ObjectiveDirection.MINIMIZE

    def evaluate_batch(
        self, candidates: Sequence[Sequence[float]]
    ) -> tuple[float, ...]:
        """Calculate the sum of squares of candidates.

        Args:
            candidates: The candidates to evaluate.

        Returns:
            One objective value per candidate, in the same order.
        """
        return tuple(fsum(x * x for x in candidate) for candidate in candidates)


@problems.register("sphere", example={})
def create_sphere() -> Sphere:
    """Build ``sphere``."""
    return Sphere()
