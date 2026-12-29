"""What a problem offers to a run."""

from collections.abc import Sequence
from typing import Protocol

from samabench.core.arrays import FloatMatrix
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection


class Problem(Protocol):
    """An objective function together with its default search space.

    An objective value depends only on the problem's parameters and the candidate, not
    on earlier calls or the order of the rows. A problem that needs random numbers uses
    a fixed seed, because otherwise two runs with the same seed could differ.
    """

    @property
    def identity(self) -> str:
        """The registered name."""

    @property
    def objective_direction(self) -> ObjectiveDirection:
        """Whether low or high objective values are better."""

    @property
    def dimension(self) -> int:
        """The number of variables of a candidate."""

    @property
    def default_space(self) -> ComponentConfig:
        """Name and parameters of the space to use when the config names none.

        The run builds the space from this, as it does from a config's ``space``.
        """

    @property
    def space_replaceable(self) -> bool:
        """Whether a config may name another space than ``default_space``."""

    def evaluate_batch(self, X: FloatMatrix) -> Sequence[float]:
        """Calculate the objective value of candidates.

        Args:
            X: One candidate per row, all inside the search space.

        Returns:
            One finite number per row, in the same order.
        """
