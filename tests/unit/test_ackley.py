from math import e, exp

import numpy as np
import pytest

from samabench.problems.ackley import Ackley


def test_value_combines_the_mean_square_and_the_mean_wave() -> None:
    # The waves add nothing at whole numbers and the most at halves.
    rows = np.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5], [0.0, 0.5]])
    values = Ackley(2).evaluate_batch(rows)
    assert values[0] == 0
    assert values[1:] == pytest.approx(
        (
            20 * (1 - exp(-0.2)),
            20 * (1 - exp(-0.1)) + e - exp(-1),
            20 * (1 - exp(-0.2 * 0.125**0.5)) + e - 1,
        )
    )
