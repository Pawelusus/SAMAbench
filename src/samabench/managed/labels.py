"""Decides which measurements count as good, for a classification surrogate."""

from decimal import ROUND_HALF_UP, Decimal

import numpy as np

from samabench.core.arrays import BoolVector, FloatVector, read_only


def good_measurements(fitness: FloatVector, share: float) -> BoolVector | None:
    """Decide which of the measurements selected for a fit are good.

    Equal fitness values are either all good or all bad, so there can be more or fewer
    good ones than ``share`` asks for.

    Args:
        fitness: The fitness of each measurement, at least two; lower is better.
        share: The wanted share of good ones, greater than 0 and less than 1. Halves are
            rounded up. At least one measurement is good and at least one is bad.

    Returns:
        Whether each measurement is good, read-only, or ``None`` if all values are equal.
    """
    # As a float, 0.29 * 50 is slightly less than 14.5 and would be rounded down.
    exact = Decimal(str(share)) * len(fitness)
    wanted = max(int(exact.to_integral_value(ROUND_HALF_UP)), 1)
    threshold = np.sort(fitness)[wanted - 1]
    good = fitness <= threshold
    if good.all():  # there has to be a bad one too
        good = fitness < threshold
    return read_only(good) if good.any() else None
