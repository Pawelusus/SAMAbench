import numpy as np
import pytest

from samabench.problems.rastrigin import Rastrigin


def test_value_is_the_sum_of_squares_plus_waves() -> None:
    # The waves add nothing at whole numbers, 10 at quarters and 20 at halves.
    rows = np.array([[0.0, 0.0], [1.0, -2.0], [0.5, 0.0], [0.25, 0.5]])
    values = Rastrigin(2).evaluate_batch(rows)
    assert values[0] == 0
    assert values == pytest.approx([0, 5, 20.25, 30.3125])
