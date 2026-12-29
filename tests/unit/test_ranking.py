from pathlib import Path

import numpy as np
import pytest

from samabench.analysis import read_runs
from samabench.analysis.ranking import SetupRanking, rank_setups
from samabench.analysis.results import collect_results
from tests.helpers import named, write_ranked_run, write_run


def rank(folder: Path) -> tuple[list[SetupRanking], list[str]]:
    """Rate the surrogates of the runs in a folder, all on the same problem."""
    (one,) = collect_results(read_runs(folder)).problems
    return rank_setups(one)


@pytest.mark.parametrize(
    "predictions,scores,tau",
    [
        ([10, 20, 30], False, 1),
        ([30, 20, 10], False, -1),
        # Two of the three pairs are in the right order: (2 - 1) / 3.
        ([10, 30, 20], False, 1 / 3),
        # Of the pairs that are not equal, both are right: 2 / sqrt(2 x 3).
        ([10, 20, 20], False, 2 / 6**0.5),
        # A higher score is better.
        ([0.9, 0.5, 0.1], True, 1),
        ([5, 5, 5], False, np.nan),
    ],
)
@pytest.mark.parametrize("direction", ["minimize", "maximize"])
def test_tau_compares_the_predicted_with_the_real_order(
    tmp_path: Path, predictions: list[float], scores: bool, tau: float, direction: str
) -> None:
    evaluated = [True, False, True]
    candidates = zip(predictions, [1.0, 2.0, 3.0], evaluated, strict=True)
    write_ranked_run(tmp_path / "run", candidates, scores=scores, direction=direction)
    ((ranking,), notes) = rank(tmp_path)
    assert ranking.tau() == pytest.approx(tau, nan_ok=True)
    assert len(notes) == np.isnan(tau)


@pytest.mark.parametrize(
    "fitness,evaluated,expected",
    [
        # The best two are the first two. A random choice of 2 of 5 finds 2 x 2 / 5.
        ([1, 2, 3, 4, 5], [0, 3], (1, 2, 0.8)),
        # The first three are among the best, because two of them are equally good.
        ([1, 2, 2, 4, 5], [0, 2], (2, 2, 1.2)),
        ([1, 2, 3], [0, 1, 2], (np.nan,) * 3),
    ],
)
def test_choice_is_compared_with_the_best_candidates(
    tmp_path: Path,
    fitness: list[float],
    evaluated: list[int],
    expected: tuple[float, ...],
) -> None:
    candidates = [(1.0, value, i in evaluated) for i, value in enumerate(fitness)]
    write_ranked_run(tmp_path / "run", candidates)
    ((ranking,), _) = rank(tmp_path)
    assert ranking.choice() == pytest.approx(expected, nan_ok=True)


GOOD = [(1.0, 1.0, True), (2.0, 2.0, False), (3.0, 3.0, False)]
BAD = [(3.0, 1.0, False), (2.0, 2.0, False), (1.0, 3.0, True)]


def test_iterations_are_summed_up_for_each_run_and_then_the_runs(
    tmp_path: Path,
) -> None:
    write_ranked_run(tmp_path / "1", GOOD, GOOD, BAD, BAD, BAD, seed=1)
    write_ranked_run(tmp_path / "2", *[GOOD] * 5, seed=2)
    write_ranked_run(tmp_path / "3", *[GOOD] * 5, BAD, seed=3)
    ((ranking,), _) = rank(tmp_path)
    # The medians of tau are -1, 1 and 1. The last iteration of the third run does not
    # count, because it comes after the budget of the others.
    assert ranking.tau() == 1
    # On average, the runs found 2/5, 1 and 1 of the one best candidate.
    assert ranking.choice() == pytest.approx((1, 1, 1 / 3))
    evaluations, shares = ranking.found_curve(5)
    # Each iteration ends a section of its own. The other five sections are empty.
    assert evaluations.tolist() == [1, 2, 3, 4, 5]
    assert shares.tolist() == [1] * 5
    assert len(ranking.runs[2].tau) == 5
    # In sections of two iterations, the first run has the shares 1, 0 and 0.
    alone = SetupRanking(ranking.result, ranking.runs[:1])
    assert alone.tau() == -1
    assert alone.found_curve(20)[1].tolist() == [1, 0, 0]
    assert alone.tau_curve(20)[0].tolist() == [2, 4, 6]


def test_runs_without_all_values_are_left_out(tmp_path: Path) -> None:
    write_ranked_run(tmp_path / "1", GOOD, seed=1)
    for seed in (2, 3):
        run = write_ranked_run(tmp_path / str(seed), BAD, seed=seed)
        file = run / "calculated-fitness.jsonl"
        file.write_text(file.read_text().splitlines()[0] + "\n")
    ((ranking,), notes) = rank(tmp_path)
    assert ranking.tau() == 1 and len(ranking.runs) == 1
    assert len(notes) == 1
    assert "leaves out 2 runs, because 2 candidates have no real fitness" in notes[0]
    assert notes[0].endswith(f"{tmp_path / '2'}, {tmp_path / '3'}")


def test_setup_without_a_surrogate_has_no_ranking(tmp_path: Path) -> None:
    write_run(tmp_path / "run", surrogate=None, strategy=named("baseline"))
    assert rank(tmp_path) == ([], ["No setup has a surrogate, so there is no ranking."])
