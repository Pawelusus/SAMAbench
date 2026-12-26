"""An initial design from a Sobol sequence."""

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
class Sobol:
    """Spreads the candidates evenly over the whole space with a scrambled sequence.

    Args:
        size: The number of candidates.
        engine: Builds SciPy's point generator for a given number of variables.
    """

    size: int
    engine: Callable[[int], "QMCEngine"]
    identity = "sobol"

    def generate(self, space: SearchSpace) -> FloatMatrix:
        """Choose the candidates.

        Args:
            space: The run's search space.

        Returns:
            One candidate per row, ``size`` rows, all inside the space.
        """
        return space.to_candidates(self.engine(space.dimension).random(self.size))


@initial_designs.register("sobol", example={"size": 4})
def create_sobol(*, size: int, seed: int) -> Sobol:
    """Build ``sobol``.

    Args:
        size: The number of candidates, a power of two. No other size spreads evenly.
        seed: The seed of the design, which the run supplies.

    Raises:
        ComponentError: If ``size`` is not a power of two.
    """
    from scipy.stats import qmc

    if size < 1 or size.bit_count() != 1:
        raise ComponentError(
            IssueCode.INVALID_COMPONENT_PARAMETERS,
            f"size must be a power of two, such as 8, 16 or 32, not {size}",
        )
    return Sobol(size, partial(qmc.Sobol, rng=seed))
