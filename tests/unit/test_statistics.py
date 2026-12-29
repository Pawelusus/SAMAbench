import numpy as np
import pytest
from scipy.stats import mannwhitneyu

from samabench.analysis.statistics import (
    correct_p_values,
    count_wins,
    explain_friedman_test,
    explain_too_few_runs,
    rank_sum_test,
)


def test_equal_results_are_half_a_win() -> None:
    assert count_wins(np.array([1.0, 2.0]), np.array([2.0, 3.0, 0.0])) == 3.5


def test_rank_sum_test_without_equal_results() -> None:
    random = np.random.default_rng(1)
    for sizes in ((1, 1), (3, 5), (10, 10), (12, 4)):
        first, second = (random.normal(size=size) for size in sizes)
        expected = mannwhitneyu(first, second - 0.5, method="exact").pvalue
        assert rank_sum_test([(first, second - 0.5)]) == pytest.approx(expected)


@pytest.mark.parametrize(
    "first,second,expected",
    [
        # The ranks are 1, 2.5, 2.5 and 4. Two of them have the sum 3.5 twice, 5 twice and
        # 6.5 twice. An even division has the sum 5.
        ([1, 2], [2, 3], 4 / 6),
        ([1, 3], [2, 2], 1.0),
        # The ranks are 1.5, 1.5, 3 and 4, and only one pair of them has the sum 3. The
        # opposite sum is 7, which is there once as well.
        ([1, 1], [2, 3], 2 / 6),
        ([5, 5], [5, 5], 1.0),
    ],
)
def test_rank_sum_test_with_equal_results(
    first: list[float], second: list[float], expected: float
) -> None:
    p_value = rank_sum_test([(np.array(first), np.array(second))])
    assert p_value == pytest.approx(expected)


def test_rank_sum_test_adds_up_groups() -> None:
    def p_value(*groups: tuple[list[float], list[float]]) -> float:
        return rank_sum_test([(np.array(a), np.array(b)) for a, b in groups])

    # The sum of the ranks is 1 or 2 in the first group and 1, 2 or 3 in the second. Of the
    # six ways to combine them, one has the sum 2 and one the opposite sum 5.
    assert p_value(([1], [2]), ([10], [20, 30])) == pytest.approx(2 / 6)
    # Opposite results cancel out.
    assert p_value(([1], [2]), ([20], [10])) == 1
    # A group whose results are all equal changes nothing.
    assert p_value(([1, 1], [2, 3]), ([7], [7, 7])) == pytest.approx(2 / 6)


def test_p_values_are_corrected_for_their_number() -> None:
    # 4 x 0.005, 3 x 0.01 and 2 x 0.03. The last one, 1 x 0.04, must not be smaller.
    corrected = correct_p_values([0.01, 0.04, 0.03, 0.005])
    assert corrected == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert correct_p_values([0.6, 0.9]).tolist() == [1.0, 1.0]


@pytest.mark.parametrize(
    "sizes,expected",
    [
        ([5] * 4, ""),
        (
            [5] * 5,
            "With 5 seeds and 10 comparisons, no difference can be significant.\n"
            "Use more seeds, or compare fewer setups that you chose before looking at the "
            "results.",
        ),
        (
            [1, 3, 3],
            "With 1 to 3 seeds and 3 comparisons, no difference can be significant.\n"
            "Use more seeds.",
        ),
        ([2, 10, 10], ""),
    ],
)
def test_too_few_runs_for_a_significant_difference(
    sizes: list[int], expected: str
) -> None:
    assert explain_too_few_runs(sizes) == expected


@pytest.mark.parametrize(
    "places,expected",
    [
        (
            [[1, 2]] * 4,
            "There is no Friedman test, because it needs at least 3 setups and 3 problems. "
            "Here are 2 setups and 4 problems.",
        ),
        # The statistic is 12 / (3 x 3 x 4) x (3² + 6² + 9²) - 3 x 3 x 4 = 6, and with two
        # degrees of freedom p is exp(-6 / 2).
        (
            [[1, 2, 3]] * 3,
            "Friedman test: p = 0.0498. The setups are not all equal.\n"
            "This does not say which ones differ.",
        ),
        (
            [[2, 2, 2]] * 3,
            "Friedman test: p = 1.000. No clear sign that the setups differ over these 3 "
            "problems.\nThis does not prove that they are equal.",
        ),
        (
            [[1, 2, 3]] * 7,
            "Friedman test: p <0.001. The setups are not all equal.\n"
            "This does not say which ones differ.",
        ),
    ],
)
def test_friedman_test_says_what_it_means(
    places: list[list[float]], expected: str
) -> None:
    assert explain_friedman_test(np.array(places, dtype=float)) == expected
