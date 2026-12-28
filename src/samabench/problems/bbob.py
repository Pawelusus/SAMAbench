"""The 24 test functions of COCO's suite ``bbob``."""

from typing import Any, Final

from samabench.core.arrays import FloatMatrix
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems

_FUNCTIONS = range(1, 25)
_DIMENSIONS = (2, 3, 5, 10, 20, 40)
_INSTANCES = range(1, 2**31)  # COCO cannot store a larger number


class BBOB:
    """Minimizes how far a function of COCO is above its best possible value.

    The best possible value is therefore 0 for every function and instance.

    Args:
        function: The ``BareProblem`` of COCO to use.
    """

    identity = "bbob"
    objective_direction = ObjectiveDirection.MINIMIZE
    space_replaceable = False

    def __init__(self, function: Any) -> None:
        self._function: Final = function
        self._best_value: Final[float] = function.best_value()
        self.dimension: Final[int] = function.dimension

    @property
    def default_space(self) -> ComponentConfig:
        """Every variable between -5 and 5, the space that COCO made them for."""
        return ComponentConfig(
            "continuous_space",
            {"lower": [-5.0] * self.dimension, "upper": [5.0] * self.dimension},
        )

    def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
        """Calculate the distance from the best possible value.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        # COCO refuses a whole matrix if it is read-only.
        return tuple(self._function(row) - self._best_value for row in X)


@problems.register("bbob", example={"function": 21, "dimension": 2}, extra="coco")
def create_bbob(*, function: int, dimension: int, instance: int = 1) -> BBOB:
    """Build ``bbob``.

    Args:
        function: The number of the function, from 1 to 24.
        dimension: The number of variables: 2, 3, 5, 10, 20 or 40.
        instance: Which shifted and rotated copy of the function to use, at least 1.

    Raises:
        ValueError: If there is no such function, number of variables or instance.
    """
    # COCO itself ends the whole process or calculates something else for some of these.
    if function not in _FUNCTIONS:
        raise ValueError("function must be from 1 to 24")
    if dimension not in _DIMENSIONS:
        raise ValueError("dimension must be 2, 3, 5, 10, 20 or 40")
    if instance not in _INSTANCES:
        raise ValueError("instance must be from 1 to 2147483647")
    import cocoex

    return BBOB(cocoex.BareProblem("bbob", function, dimension, instance))
