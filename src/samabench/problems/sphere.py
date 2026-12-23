"""The Sphere problem: the sum of squared coordinates."""

from collections.abc import Sequence
from math import fsum

from samabench.core.enums import ObjectiveDirection


class Sphere:
    """Minimizes the sum of squares; the optimum is 0 at the origin."""

    identity = "sphere"
    objective_direction = ObjectiveDirection.MINIMIZE

    def evaluate_batch(
        self, candidates: Sequence[Sequence[float]]
    ) -> tuple[float, ...]:
        """Return one objective value per candidate."""
        return tuple(fsum(x * x for x in candidate) for candidate in candidates)


def create_sphere() -> Sphere:
    """Build ``sphere``."""
    return Sphere()
