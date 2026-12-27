import numpy as np
import pytest

from samabench.managed.labels import good_measurements


@pytest.mark.parametrize(
    "fitness,good",
    [
        ([5, 1, 3, 2, 4], [False, True, False, True, False]),
        ([2, 4, 1, 3, 2], [True, False, True, False, True]),
        ([2, 2, 1, 2, 2], [False, False, True, False, False]),
    ],
)
def test_equal_values_are_all_good_or_all_bad(
    fitness: list[float], good: list[bool]
) -> None:
    labels = good_measurements(np.array(fitness), 0.4)
    assert labels is not None
    assert labels.tolist() == good


def test_nothing_is_good_if_all_values_are_equal() -> None:
    assert good_measurements(np.full(5, 2.0), 0.4) is None


@pytest.mark.parametrize(
    "share,count,expected",
    [
        (0.01, 5, 1),
        (0.99, 5, 4),
        # Exactly 14.5, but slightly less when it is calculated with floats.
        (0.29, 50, 15),
    ],
)
def test_share_becomes_a_whole_number(share: float, count: int, expected: int) -> None:
    labels = good_measurements(np.arange(float(count)), share)
    assert labels is not None
    assert labels.sum() == expected
