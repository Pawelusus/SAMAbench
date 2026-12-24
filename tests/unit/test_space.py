from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from samabench.errors import ComponentError, ContractError, IssueCode
from samabench.spaces.continuous_space import ContinuousSpace, create_continuous_space

SPACE = ContinuousSpace([0.0, -1.0], [10.0, 1.0])


@st.composite
def spaces_with_points(draw: st.DrawFn) -> tuple[ContinuousSpace, np.ndarray]:
    dimension = draw(st.integers(1, 4))

    def numbers(low: float, high: float) -> list[float]:
        return draw(
            st.lists(st.floats(low, high), min_size=dimension, max_size=dimension)
        )

    lower = numbers(-1e6, 1e6)
    widths = numbers(1e-3, 1e6)
    space = ContinuousSpace(lower, [a + b for a, b in zip(lower, widths, strict=True)])
    count = draw(st.integers(1, 5))
    return space, np.array([numbers(0.0, 1.0) for _ in range(count)])


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        ([True], [2.0]),
        (["-1"], [1.0]),
        ("0", "1"),
        ([None], [1.0]),
        ([float("nan")], [1.0]),
        ([0.0], [float("inf")]),
        ([0.0], [10**400]),
        ([], []),
        ([0.0], [1.0, 2.0]),
        ([1.0], [1.0]),
        ([0.0, 2.0], [1.0, 1.0]),
    ],
)
def test_invalid_bounds_are_refused(lower: Any, upper: Any) -> None:
    with pytest.raises(ComponentError) as caught:
        create_continuous_space(lower=lower, upper=upper)
    assert caught.value.code is IssueCode.INVALID_SEARCH_SPACE


def test_contains_answers_for_each_row() -> None:
    rows = [[0.0, 1.0], [10.0, -1.0], [10.1, 0.0], [np.nan, 0.0], [np.inf, 0.0]]
    assert SPACE.contains(np.array(rows)).tolist() == [True, True, False, False, False]


@pytest.mark.parametrize("width", [1, 3])
def test_rows_of_the_wrong_width_are_outside(width: int) -> None:
    assert SPACE.contains(np.zeros((2, width))).tolist() == [False, False]


def test_repair_clips_into_the_bounds() -> None:
    repaired = SPACE.repair(np.array([[-5.0, 0.5], [3.0, 7.0]]))
    assert repaired.tolist() == [[0.0, 0.5], [3.0, 1.0]]


def test_distance_counts_every_variable_equally() -> None:
    start = np.array([[0.0, -1.0]])
    others = np.array([[10.0, -1.0], [0.0, 1.0], [10.0, 1.0]])
    distances = SPACE.pairwise_distance(start, others)
    np.testing.assert_allclose(distances, [[1.0, 1.0, np.sqrt(2.0)]])


def test_invalid_candidates_are_a_contract_error() -> None:
    for method, row in [
        (SPACE.repair, [np.nan, 0.0]),
        (SPACE.repair, [0.0]),
        (SPACE.to_features, [11.0, 0.0]),
        (SPACE.to_candidates, [1.1, 0.0]),
        (SPACE.to_candidates, [np.nan, 0.0]),
    ]:
        with pytest.raises(ContractError):
            method(np.array([row]))


def test_point_at_one_gives_exactly_the_upper_bound() -> None:
    # Here lower + 1 * (upper - lower) rounds to a number above upper.
    space = ContinuousSpace([-0.1], [0.2])
    assert space.to_candidates(np.array([[1.0]])).tolist() == [[0.2]]


@given(spaces_with_points())
def test_features_and_back_give_the_same_candidate(
    case: tuple[ContinuousSpace, np.ndarray],
) -> None:
    space, points = case
    candidates = space.to_candidates(points)
    assert space.contains(candidates).all()
    assert np.allclose(space.to_candidates(space.to_features(candidates)), candidates)


def test_samples_are_inside_and_read_only() -> None:
    samples = SPACE.sample(np.random.default_rng(3), 50)
    assert samples.shape == (50, 2)
    assert SPACE.contains(samples).all()
    assert not samples.flags.writeable
