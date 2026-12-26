"""An initial design from a Latin hypercube."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import initial_designs

if TYPE_CHECKING:
    from scipy.stats.qmc import QMCEngine


@dataclass(frozen=True, slots=True)
class LatinHypercube:
    """Spreads the candidates evenly over the range of each variable.

    Each variable's range is cut into ``size`` equal parts, and every part holds exactly
    one candidate.

    Args:
        size: The number of candidates.
        engine: Builds SciPy's point generator for a given number of variables.
    """

    size: int
    engine: Callable[[int], "QMCEngine"]
    identity = "latin_hypercube"

    def generate(self, space: SearchSpace) -> FloatMatrix:
        """Choose the candidates.

        Args:
            space: The run's search space.

        Returns:
            One candidate per row, ``size`` rows, all inside the space.
        """
        return space.to_candidates(self.engine(space.dimension).random(self.size))


@initial_designs.register("latin_hypercube", example={"size": 4})
def create_latin_hypercube(*, size: int, seed: int) -> LatinHypercube:
    """Build ``latin_hypercube``.

    Args:
        size: The number of candidates, at least 1.
        seed: The seed of the design, which the run supplies.

    Raises:
        ComponentError: If ``size`` is below 1.
    """
    from scipy.stats import qmc

    if size < 1:
        raise ComponentError(
            IssueCode.INVALID_COMPONENT_PARAMETERS, "size must be at least 1"
        )
    return LatinHypercube(size, partial(qmc.LatinHypercube, rng=seed))
