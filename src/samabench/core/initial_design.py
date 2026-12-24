"""What an initial design offers to a run."""

from typing import Protocol

from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace


class InitialDesign(Protocol):
    """Chooses the candidates of a run's first iteration."""

    @property
    def identity(self) -> str:
        """The registered name."""

    @property
    def size(self) -> int:
        """The number of candidates."""

    def generate(self, space: SearchSpace) -> FloatMatrix:
        """Choose the candidates.

        Args:
            space: The run's search space.

        Returns:
            One candidate per row, ``size`` rows, all inside the space.
        """
