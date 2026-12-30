"""The cantilever beam problem: place bars so that a plate bends little."""

from itertools import product
from math import cos, log10, pi, sin
from typing import Annotated, Final

import numpy as np
from pydantic import Field
from threadpoolctl import ThreadpoolController

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems

# The plate is twice as long as high and divided into square elements.
_COLUMNS, _ROWS = 100, 50
# A bar's middle along and up the plate, its angle, length and thickness. The unit of
# length is the height of the plate.
_LOWEST = [0.0, 0.0, -pi / 2, 0.3, 0.1]
_HIGHEST = [2.0, 1.0, pi / 2, 2.5, 0.5]
# The share of material above the limit is added to the value this many times.
_PENALTY = 5
# Without a little stiffness in empty elements, the equations would have no solution.
_EMPTY = 0.001
_POISSON_RATIO = 0.3

Bars = Annotated[int, Field(ge=1)]
ShareOfPlate = Annotated[float, Field(gt=0, le=1)]


class CantileverBeam:
    """Minimizes how far a plate made of a few bars bends under a force.

    The plate is fixed at its left edge, and the force pulls down at the middle of its
    right edge. The value is the decimal logarithm of how many times as far the plate
    bends as a solid one, plus a penalty if it uses too much material.

    Args:
        bars: How many bars there are. Each one has five variables.
        material_limit: More material than this share of the plate makes the value worse.
    """

    identity = "cantilever_beam"
    objective_direction = ObjectiveDirection.MINIMIZE
    space_replaceable = False

    def __init__(self, bars: int, material_limit: float) -> None:
        # Imported here, because loading it would slow down every start of the library.
        from scipy.linalg import solveh_banded

        self.dimension: Final = bars * len(_LOWEST)
        self._bars: Final = bars
        self._material_limit: Final = material_limit
        self._solve: Final = solveh_banded
        self._threads: Final = ThreadpoolController()
        self._x: Final = (np.arange(_COLUMNS)[:, None] + 0.5) / _ROWS
        self._y: Final = (np.arange(_ROWS) + 0.5) / _ROWS
        # Counting the corners of the elements upwards, column after column, keeps all
        # entries of the matrix close to its diagonal.
        corners = np.arange((_COLUMNS + 1) * (_ROWS + 1)).reshape(_COLUMNS + 1, -1)
        around = (
            corners[:-1, :-1],
            corners[1:, :-1],
            corners[1:, 1:],
            corners[:-1, 1:],
        )
        of_element = np.stack(around, axis=-1).reshape(-1, 4)
        # Every corner can move along the plate and upwards.
        moves = (2 * of_element[:, :, None] + [0, 1]).reshape(-1, 8)
        self._moves: Final = 2 * corners.size
        self._fixed: Final = 2 * (_ROWS + 1)
        self._loaded: Final = 2 * int(corners[-1, _ROWS // 2]) + 1 - self._fixed
        # The matrix is symmetric, so only its diagonal and what is below it are stored:
        # one row for each distance from the diagonal, as SciPy expects it.
        below = moves[0][:, None] - moves[0]
        lower = below >= 0
        columns = np.broadcast_to(moves[:, None, :], (len(moves), 8, 8))[:, lower]
        self._places: Final = (below[lower] * self._moves + columns).ravel()
        self._distances: Final = int(below.max()) + 1
        self._element: Final = _element_stiffness()[lower]
        self._solid: Final = self.bending(np.ones((_COLUMNS, _ROWS)))

    @property
    def default_space(self) -> ComponentConfig:
        """The bounds of the five variables of a bar, once for every bar."""
        return ComponentConfig(
            "continuous_space",
            {"lower": _LOWEST * self._bars, "upper": _HIGHEST * self._bars},
        )

    def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
        """Simulate one plate after the other.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        return tuple(map(self._evaluate, X))

    def _evaluate(self, candidate: FloatVector) -> float:
        """Calculate the value of one candidate.

        Args:
            candidate: The five variables of the first bar, then those of the others.
        """
        material = self.material(candidate)
        excess = max(0.0, float(material.mean()) - self._material_limit)
        return log10(self.bending(material) / self._solid) + _PENALTY * excess

    def material(self, candidate: FloatVector) -> FloatMatrix:
        """Calculate how much material the bars put into each element.

        The edge of a bar is one element wide. Without this soft edge, a small move of a
        bar would often change nothing. What lies outside the plate is lost.

        Args:
            candidate: The five variables of the first bar, then those of the others.

        Returns:
            A share from 0 to 1 for each element: one row for each column of the plate,
            from left to right, with its elements from the bottom to the top.
        """
        shares = np.zeros((_COLUMNS, _ROWS))
        for middle_x, middle_y, angle, length, thickness in candidate.reshape(
            self._bars, -1
        ):
            x, y = self._x - middle_x, self._y - middle_y
            along = np.abs(x * cos(angle) + y * sin(angle)) - length / 2
            across = np.abs(y * cos(angle) - x * sin(angle)) - thickness / 2
            # The distance from the edge of the bar, negative inside.
            distance = np.maximum(along, across)
            shares = np.maximum(shares, np.clip(0.5 - _ROWS * distance, 0, 1))
        return shares

    def bending(self, material: FloatMatrix) -> float:
        """Calculate how far the loaded point moves, with the finite element method.

        Args:
            material: The share of material in each element, as ``material`` returns it.

        Returns:
            The distance for a force of 1 and a material with a stiffness of 1.
        """
        stiffness = _EMPTY + (1 - _EMPTY) * material.reshape(-1, 1)
        size = self._distances * self._moves
        matrix = np.bincount(self._places, (stiffness * self._element).ravel(), size)
        matrix = matrix.reshape(self._distances, -1)[:, self._fixed :]
        force = np.zeros(self._moves - self._fixed)
        force[self._loaded] = 1
        # The last digits depend on the number of threads, and more than one is slower.
        with self._threads.limit(limits=1, user_api="blas"):
            moved = self._solve(matrix, force, lower=True)
        return float(moved[self._loaded])


def _element_stiffness() -> FloatMatrix:
    """Calculate how strongly the corners of a solid element resist being moved.

    Returns:
        One row and one column for each move: the first corner along the plate and
        upwards, then the others, counterclockwise from the bottom left.
    """
    # Plane stress: the plate is thin, and nothing presses on its faces.
    law = np.array(
        [
            [1, _POISSON_RATIO, 0],
            [_POISSON_RATIO, 1, 0],
            [0, 0, (1 - _POISSON_RATIO) / 2],
        ]
    ) / (1 - _POISSON_RATIO**2)
    corner_x, corner_y = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])
    result = np.zeros((8, 8))
    # Four points are enough to integrate exactly over an element from -1 to 1.
    for x, y in product((-(3**-0.5), 3**-0.5), repeat=2):
        slope_x = corner_x * (1 + y * corner_y) / 4
        slope_y = corner_y * (1 + x * corner_x) / 4
        strain = np.zeros((3, 8))
        strain[0, 0::2] = strain[2, 1::2] = slope_x
        strain[1, 1::2] = strain[2, 0::2] = slope_y
        result += strain.T @ law @ strain
    return result


@problems.register("cantilever_beam", example={})
def create_cantilever_beam(
    *, bars: Bars = 3, material_limit: ShareOfPlate = 0.4
) -> CantileverBeam:
    """Build ``cantilever_beam``.

    Args:
        bars: How many bars there are, at least 1. Each one has five variables.
        material_limit: More material than this share of the plate makes the value worse.
            With 1, there is no limit.
    """
    return CantileverBeam(bars, material_limit)
