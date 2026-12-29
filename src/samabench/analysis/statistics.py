"""Tests whether setups really differ, or whether chance can explain their results."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np

from samabench.analysis.tables import count_text
from samabench.core.arrays import FloatMatrix, FloatVector

SIGNIFICANT = 0.05


@dataclass(frozen=True, slots=True, eq=False)
class PairTests:
    """The tests of every setup against every other.

    Args:
        wins: How often a run of the setup in the row is better than a run of the setup in
            the column. An equal result is half a win.
        p_values: The p-value of each pair, corrected for the number of pairs.
    """

    wins: FloatMatrix
    p_values: FloatMatrix


def compare_pairs(results: Sequence[FloatVector]) -> PairTests:
    """Compare every setup with every other.

    Args:
        results: The results of the runs of each setup, for at least two setups. Lower is
            better.
    """
    wins = np.array([[count_wins(one, other) for other in results] for one in results])
    p_values = np.ones_like(wins)
    pairs = tuple(np.triu_indices(len(results), k=1))
    tests = [rank_sum_test([pair]) for pair in combinations(results, 2)]
    p_values[pairs] = correct_p_values(tests)
    return PairTests(wins, np.minimum(p_values, p_values.T))


def count_wins(first: FloatVector, second: FloatVector) -> float:
    """Compare every result of one setup with every result of another.

    Args:
        first: The results of one setup. Lower is better.
        second: The results of the other one.

    Returns:
        How often the first one is better. An equal result is half a win.
    """
    difference = np.subtract.outer(first, second)
    return float(np.sum(difference < 0) + np.sum(difference == 0) / 2)


def rank_sum_test(groups: Iterable[tuple[FloatVector, FloatVector]]) -> float:
    """Calculate the exact p-value of the Wilcoxon rank-sum test, for one or more groups.

    In each group, all results are ranked together, and equal ones share the average of
    their ranks. If both sides were equally good, every way to divide the ranks between
    them would be equally likely. The sums of the ranks are added up over the groups, so
    results of different groups are never compared.

    Args:
        groups: The results of one side and of the other one in each group.

    Returns:
        The share of all ways to divide the ranks that differ from an even division at
        least as much as the real one.
    """
    from scipy.stats import rankdata

    chances = np.ones(1)
    even = real = 0
    for first, second in groups:
        # Doubled, because an average rank can end in one half.
        ranks = np.rint(2 * rankdata(np.concatenate([first, second]))).astype(np.int64)
        in_group = _rank_sum_chances(len(first), tuple(sorted(ranks.tolist())))
        chances = np.convolve(chances, in_group)
        even += len(first) * (len(ranks) + 1)
        real += int(ranks[: len(first)].sum())
    as_clear = np.abs(np.arange(len(chances)) - even) >= abs(real - even)
    return min(1.0, float(chances[as_clear].sum()))


@lru_cache(maxsize=16)
def _rank_sum_chances(size: int, ranks: tuple[int, ...]) -> FloatVector:
    """Calculate how likely each sum is if some of the ranks are drawn by chance.

    Args:
        size: How many ranks are drawn.
        ranks: All ranks.

    Returns:
        The probability of every sum, from 0 to the sum of all ranks.
    """
    # A row for every number of drawn ranks, and a column for every sum. The ranks are
    # added one after another: of n ranks, k are drawn, and the last one is among them with
    # the probability k / n.
    chances = np.zeros((size + 1, sum(ranks) + 1))
    chances[0, 0] = 1.0
    end = 1  # All larger sums are still impossible.
    for number, rank in enumerate(ranks, start=1):
        most = min(number, size)
        share = np.arange(1, most + 1)[:, np.newaxis] / number
        with_it = chances[:most, :end] * share
        chances[1 : most + 1, :end] *= 1 - share
        chances[1 : most + 1, rank : rank + end] += with_it
        end += rank
    return np.asarray(chances[size])


def correct_p_values(p_values: Sequence[float]) -> FloatVector:
    """Correct p-values with the method of Holm, because many tests were made.

    Among many tests, some give a small p-value by chance. The smallest one is therefore
    multiplied by the number of tests, the next one by one less, and so on. None becomes
    smaller than the one before it.

    Args:
        p_values: The p-values of all tests.
    """
    order = np.argsort(p_values)
    factors = len(p_values) - np.arange(len(p_values))
    larger = np.maximum.accumulate(np.asarray(p_values)[order] * factors)
    corrected = np.empty(len(p_values))
    corrected[order] = np.minimum(larger, 1.0)
    return corrected


def explain_too_few_runs(sizes: Sequence[int]) -> str:
    """Say if no difference between setups can be significant, whatever their results are.

    Args:
        sizes: The number of runs of each setup.

    Returns:
        The explanation, or an empty text if a difference can be significant.
    """
    *_, second, first = sorted(sizes)
    # If one setup wins every comparison, only two ways to divide the ranks are as clear.
    smallest = 2 / comb(first + second, first)
    pairs = comb(len(sizes), 2)
    if smallest * pairs < SIGNIFICANT:
        return ""
    seeds = count_text(first, "seed")
    if min(sizes) < first:
        seeds = f"{min(sizes)} to {seeds}"
    advice = "Use more seeds."
    if smallest < SIGNIFICANT:
        advice = (
            "Use more seeds, or compare fewer setups that you chose before looking at the "
            "results."
        )
    return (
        f"With {seeds} and {count_text(pairs, 'comparison')}, no difference can be "
        f"significant.\n{advice}"
    )


def explain_friedman_test(places: FloatMatrix) -> str:
    """Test whether the places of setups differ more than by chance, and say what it means.

    Args:
        places: One row for each problem, with the place of every setup on it.
    """
    problems, setups = places.shape
    if min(problems, setups) < 3:
        return (
            "There is no Friedman test, because it needs at least 3 setups and 3 problems. "
            f"Here are {count_text(setups, 'setup')} and "
            f"{count_text(problems, 'problem')}."
        )
    from scipy.stats import friedmanchisquare

    # SciPy cannot calculate it if all setups are equal on every problem.
    equal = bool(np.all(places == places[0, 0]))
    p_value = 1.0 if equal else float(friedmanchisquare(*places.T).pvalue)
    sign = "" if p_value < 0.001 else "= "
    text = f"Friedman test: p {sign}{p_value_text(p_value)}. "
    if p_value < SIGNIFICANT:
        return (
            f"{text}The setups are not all equal.\nThis does not say which ones differ."
        )
    return (
        f"{text}No clear sign that the setups differ over these {problems} problems.\n"
        "This does not prove that they are equal."
    )


def p_value_text(p_value: float) -> str:
    """Write a p-value with three decimals.

    Args:
        p_value: The p-value. One that is only just significant gets a fourth decimal,
            because it would look like the limit without it.
    """
    if p_value < 0.001:
        return "<0.001"
    text = f"{p_value:.3f}"
    if p_value < SIGNIFICANT and float(text) == SIGNIFICANT:
        return f"{p_value:.4f}"
    return text
