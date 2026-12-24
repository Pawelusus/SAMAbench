"""What a search space offers to every other component."""

from typing import Protocol

import numpy as np

from samabench.core.arrays import BoolVector, FloatMatrix


class SearchSpace(Protocol):
    """The set of candidates a run may propose, and how they relate to each other.

    A candidate is a row of numbers, one per variable.
    """

    @property
    def dimension(self) -> int:
        """The number of variables of a candidate."""

    def sample(self, rng: np.random.Generator, count: int) -> FloatMatrix:
        """Draw candidates uniformly.

        Args:
            rng: The source of random numbers.
            count: The number of candidates.

        Returns:
            One candidate per row.
        """

    def contains(self, X: FloatMatrix) -> BoolVector:
        """Tell which candidates lie inside the space.

        Args:
            X: One candidate per row.

        Returns:
            One value per row; ``False`` for a wrong number of variables.
        """

    def repair(self, X: FloatMatrix) -> FloatMatrix:
        """Turn rows that may lie outside the space into candidates inside it.

        Args:
            X: One row per candidate. A row that lies inside is not changed.

        Returns:
            One candidate per row, in the same order.
        """

    def to_features(self, X: FloatMatrix) -> FloatMatrix:
        """Describe candidates by numbers that a surrogate can compare.

        Args:
            X: One candidate per row, all inside the space.

        Returns:
            One row per candidate. It may have more columns than the candidate has
            variables.
        """

    def to_candidates(self, Z: FloatMatrix) -> FloatMatrix:
        """Turn evenly spread points into evenly spread candidates.

        This need not undo ``to_features``.

        Args:
            Z: One point per row, with one number from 0 to 1 per variable: how far
                along the variable's range the candidate lies.

        Returns:
            One candidate per row, all inside the space.
        """

    def pairwise_distance(self, X: FloatMatrix, Y: FloatMatrix) -> FloatMatrix:
        """Measure how different candidates are; every variable counts equally.

        Args:
            X: One candidate per row, all inside the space.
            Y: The candidates to compare them with, in the same form.

        Returns:
            One row per candidate of ``X`` and one column per candidate of ``Y``.
        """
