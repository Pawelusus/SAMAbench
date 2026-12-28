import numpy as np

from samabench.problems.sphere import Sphere


def test_value_is_the_sum_of_squares() -> None:
    rows = np.array([[0.0, 0.0], [3.0, -4.0], [0.5, 1.0]])
    assert Sphere(2).evaluate_batch(rows) == (0.0, 25.0, 1.25)
