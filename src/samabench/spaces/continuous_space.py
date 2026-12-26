"""The continuous search space: a lower and an upper bound per variable."""

from collections.abc import Sequence
from typing import Final

import numpy as np

from samabench.archive.measured import is_finite_number
from samabench.core.arrays import (
    BoolVector,
    FloatMatrix,
    FloatVector,
    float_matrix,
    read_only,
)
from samabench.errors import ComponentError, ContractError, IssueCode
from samabench.registry.builtins import spaces


class ContinuousSpace:
    """All points between finite bounds, the bounds included.

    Args:
        lower: The lowest value of each variable.
        upper: The highest value of each variable, above its lowest.

    Raises:
        ComponentError: If a bound is not a finite number, or the bounds do not fit
            together.
    """

    def __init__(self, lower: Sequence[float], upper: Sequence[float]) -> None:
        self.lower: Final = _bounds(lower, "lower")
        self.upper: Final = _bounds(upper, "upper")
        if len(self.lower) != len(self.upper):
            raise _invalid_space("lower and upper must have the same length")
        if np.any(self.lower >= self.upper):
            raise _invalid_space("every lower bound must be less than its upper bound")

    @property
    def dimension(self) -> int:
        """The number of variables of a candidate."""
        return len(self.lower)

    def sample(self, rng: np.random.Generator, count: int) -> FloatMatrix:
        """Draw candidates uniformly.

        Args:
            rng: The source of random numbers.
            count: The number of candidates.

        Returns:
            One candidate per row.
        """
        size = (count, self.dimension)
        return read_only(rng.uniform(self.lower, self.upper, size))

    def contains(self, X: FloatMatrix) -> BoolVector:
        """Tell which candidates lie inside the space.

        Args:
            X: One candidate per row.

        Returns:
            One value per row; ``False`` for NaN or a wrong number of variables.
        """
        rows = float_matrix(X, "the candidates")
        if rows.shape[1] != self.dimension:
            return np.zeros(len(rows), dtype=np.bool_)
        inside = (rows >= self.lower) & (rows <= self.upper)
        return np.asarray(inside.all(axis=1), dtype=np.bool_)

    def repair(self, X: FloatMatrix) -> FloatMatrix:
        """Move every value that lies outside its bounds to the nearest bound.

        Args:
            X: One row per candidate, with finite values.

        Returns:
            One candidate per row, in the same order.

        Raises:
            ContractError: If a value is infinite or NaN, or the width is wrong.
        """
        rows = self._rows(X)
        if not np.isfinite(rows).all():
            raise _contract_error("only finite candidates can be repaired")
        return read_only(rows.clip(self.lower, self.upper))

    def to_features(self, X: FloatMatrix) -> FloatMatrix:
        """Scale every variable to the range from 0 to 1.

        Args:
            X: One candidate per row, all inside the space.

        Returns:
            One row per candidate: 0 stands for a lower bound, 1 for an upper one.

        Raises:
            ContractError: If a candidate lies outside the space.
        """
        rows = self._rows(X)
        if not self.contains(rows).all():
            raise _contract_error("only candidates inside the space have features")
        return read_only((rows - self.lower) / (self.upper - self.lower))

    def to_candidates(self, Z: FloatMatrix) -> FloatMatrix:
        """Turn points between 0 and 1 into candidates; this undoes ``to_features``.

        Args:
            Z: One point per row, with one number from 0 to 1 per variable: how far
                the candidate lies between the lower and the upper bound.

        Returns:
            One candidate per row, all inside the space.

        Raises:
            ContractError: If a number lies outside 0 to 1, or the width is wrong.
        """
        rows = self._rows(Z)
        if not ((rows >= 0) & (rows <= 1)).all():
            raise _contract_error("only numbers from 0 to 1 give a candidate")
        candidates = self.lower + rows * (self.upper - self.lower)
        # Rounding can put a candidate just above its upper bound.
        return read_only(candidates.clip(self.lower, self.upper))

    def pairwise_distance(self, X: FloatMatrix, Y: FloatMatrix) -> FloatMatrix:
        """Measure the straight-line distance between the features of candidates.

        Args:
            X: One candidate per row, all inside the space.
            Y: The candidates to compare them with, in the same form.

        Returns:
            One row per candidate of ``X`` and one column per candidate of ``Y``.

        Raises:
            ContractError: If a candidate lies outside the space.
        """
        differences = self.to_features(X)[:, None, :] - self.to_features(Y)[None, :, :]
        return read_only(np.sqrt((differences**2).sum(axis=2)))

    def _rows(self, X: FloatMatrix) -> FloatMatrix:
        """Copy candidates into a matrix with one column per variable.

        Args:
            X: One candidate per row.

        Raises:
            ContractError: If a value is not a number, or the width is wrong.
        """
        return float_matrix(X, "the candidates", columns=self.dimension)


@spaces.register("continuous_space", example={"lower": [-1.0], "upper": [1.0]})
def create_continuous_space(
    *, lower: list[float], upper: list[float]
) -> ContinuousSpace:
    """Build ``continuous_space``.

    Args:
        lower: The lowest value of each variable.
        upper: The highest value of each variable, above its lowest.

    Raises:
        ComponentError: If the bounds are invalid.
    """
    return ContinuousSpace(lower, upper)


def _bounds(values: Sequence[float], name: str) -> FloatVector:
    """Check one list of bounds and turn it into a read-only vector.

    Args:
        values: One bound per variable.
        name: ``lower`` or ``upper``, for the error message.

    Raises:
        ComponentError: If the list is empty or holds anything but finite numbers.
    """
    # NumPy would silently turn a Boolean or the text "1" into a number.
    if not isinstance(values, (list, tuple)) or not values:
        raise _invalid_space(f"{name} must be a non-empty list of numbers")
    for index, value in enumerate(values):
        if not is_finite_number(value):
            raise _invalid_space(f"{name}[{index}] is {value!r}, not a finite number")
    return read_only(np.array(values, dtype=np.float64))


def _invalid_space(message: str) -> ComponentError:
    """Build the error for bounds that do not describe a space.

    Args:
        message: What is wrong with the bounds.
    """
    return ComponentError(IssueCode.INVALID_SEARCH_SPACE, message)


def _contract_error(message: str) -> ContractError:
    """Build the error for candidates the space cannot work with.

    Args:
        message: What is wrong with the candidates.
    """
    return ContractError(IssueCode.INTERNAL_CONTRACT_ERROR, message)
