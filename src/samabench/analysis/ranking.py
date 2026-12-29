"""Rates how well the surrogate of a run told good candidates from bad ones."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from samabench.analysis.results import ProblemResults, SetupResult
from samabench.analysis.runs import Run
from samabench.analysis.tables import count_text
from samabench.core.arrays import BoolVector, FloatMatrix, FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.output.jsonl import read_rows
from samabench.output.writers import CALCULATED_FITNESS_FILE, PREDICTIONS_FILE

# A curve has one point for each of this many equal parts of the run.
_SECTIONS = 10


@dataclass(frozen=True, slots=True, eq=False)
class RunRanking:
    """How well the surrogate of one run ranked the candidates of each iteration.

    Args:
        evaluations: How many evaluations the run had made at the end of each iteration
            with predictions.
        tau: Kendall's tau between the predicted and the real order of the candidates. It
            is NaN if all of them have the same prediction or the same fitness.
        measured: How many candidates were evaluated. This and the fields below are NaN if
            the strategy did not choose, because it evaluated all candidates of a
            generation or none.
        found: How many of them are among the really best ones, of which there are as many.
        at_random: How many of the best ones a random choice would find on average.
    """

    evaluations: FloatVector
    tau: FloatVector
    measured: FloatVector
    found: FloatVector
    at_random: FloatVector


@dataclass(frozen=True, slots=True, eq=False)
class SetupRanking:
    """How well the surrogate of a setup ranked candidates in all of its runs.

    Args:
        result: The setup and its results.
        runs: The rankings of its runs.
    """

    result: SetupResult
    runs: tuple[RunRanking, ...]

    def tau(self) -> float:
        """Calculate the median of tau over the iterations, and then over the runs."""
        return _median([_median(run.tau) for run in self.runs])

    def choice(self) -> tuple[float, float, float]:
        """Say how good the choice of the evaluated candidates was.

        Returns:
            How many of the best were found, how many were evaluated, and how many of the
            best a random choice would find. Each is the mean over the iterations and then
            the median over the runs, or NaN if the strategy did not choose.
        """
        found, measured, at_random = (
            _median([_mean(getattr(run, name)) for run in self.runs])
            for name in ("found", "measured", "at_random")
        )
        return found, measured, at_random

    def tau_curve(self, budget: int) -> tuple[FloatVector, FloatVector]:
        """Follow tau over the run.

        Args:
            budget: The number of evaluations at which the curve ends.

        Returns:
            The end of each section of the run, in evaluations, and the median of the
            iterations in it. Sections without a value are left out.
        """
        return self._curve([run.tau for run in self.runs], _median, budget)

    def found_curve(self, budget: int) -> tuple[FloatVector, FloatVector]:
        """Follow which share of the best candidates was evaluated.

        Args:
            budget: The number of evaluations at which the curve ends.

        Returns:
            The end of each section of the run, in evaluations, and the mean of the
            iterations in it. Sections without a value are left out.
        """
        shares = [run.found / run.measured for run in self.runs]
        return self._curve(shares, _mean, budget)

    def _curve(
        self,
        values: Sequence[FloatVector],
        average: Callable[[Iterable[float]], float],
        budget: int,
    ) -> tuple[FloatVector, FloatVector]:
        """Sum up each section of the run, because single iterations differ too much.

        Args:
            values: The values of each run, one for each iteration.
            average: Sums up the iterations of a run in one section. The runs are always
                summed up by their median.
            budget: The number of evaluations at which the last section ends.

        Returns:
            The ends of the sections and their values, without sections that have none.
        """
        sections = [np.ceil(_SECTIONS * run.evaluations / budget) for run in self.runs]
        numbers = np.arange(1, _SECTIONS + 1)
        medians = np.array(
            [
                _median(
                    average(of_run[inside == number])
                    for of_run, inside in zip(values, sections, strict=True)
                )
                for number in numbers
            ]
        )
        known = ~np.isnan(medians)
        return numbers[known] * budget / _SECTIONS, medians[known]


def rank_setups(one: ProblemResults) -> tuple[list[SetupRanking], list[str]]:
    """Rate the surrogates of all setups on one problem.

    Args:
        one: The results on the problem.

    Returns:
        The rankings of the setups that have one, in the same order as the results, and
        what to know about them, such as runs whose values were not calculated.
    """
    rankings = []
    missing: dict[str, int] = {}
    unordered = total = 0
    for result in one.setups:
        of_setup = []
        for run in result.runs:
            if run.surrogate_seconds is None:
                continue
            ranking = _rank_run(run, one.budget)
            if isinstance(ranking, int):
                missing[str(run.folder)] = ranking
            else:
                of_setup.append(ranking)
                unordered += int(np.isnan(ranking.tau).sum())
                total += len(ranking.tau)
        if of_setup:
            rankings.append(SetupRanking(result, tuple(of_setup)))
    notes = []
    if not rankings and not missing:
        notes.append("No setup has a surrogate, so there is no ranking.")
    if missing:
        folders = list(missing)
        more = f" and {len(folders) - 3} more" if len(folders) > 3 else ""
        notes.append(
            f"The ranking leaves out {count_text(len(folders), 'run')}, because "
            f"{sum(missing.values())} candidates have no real fitness. 'samabench "
            f"calculate-fitness' calculates it: {', '.join(folders[:3])}{more}"
        )
    if unordered:
        notes.append(
            f"{unordered} of {count_text(total, 'iteration')} have no tau, because all "
            "candidates had the same prediction or the same fitness."
        )
    return rankings, notes


def _rank_run(run: Run, budget: int) -> RunRanking | int:
    """Rate the surrogate of one run in every iteration.

    Args:
        run: The run, which has a surrogate.
        budget: Only iterations that ended after at most this many evaluations count.

    Returns:
        The ranking, or the number of candidates whose real fitness is missing.
    """
    rows = read_rows(run.folder / PREDICTIONS_FILE)
    # Lower is better for the fitness and the predicted fitness, but not for a score.
    sign = 1 if run.direction is ObjectiveDirection.MINIMIZE else -1
    calculated = {
        row["prediction_id"]: row["fitness"]
        for row in read_rows(run.folder / CALCULATED_FITNESS_FILE)
    }
    fitness = np.array(
        [
            calculated.get(row["prediction_id"], np.nan)
            if row["evaluation_id"] is None
            else sign * run.objectives[row["evaluation_id"] - 1]
            for row in rows
        ]
    )
    if missing := int(np.isnan(fitness).sum()):
        return missing
    predicted = np.array(
        [
            row["predicted_fitness"]
            if row["predicted_score"] is None
            else -row["predicted_score"]
            for row in rows
        ]
    )
    ids = np.array([row["evaluation_id"] or 0 for row in rows])
    iterations = np.array([row["iteration"] for row in rows])
    generations = np.array([row["generation"] for row in rows])
    results = []
    for iteration in np.unique(iterations):
        inside = np.flatnonzero(iterations == iteration)
        if (end := ids[inside].max()) > budget:
            break
        # Only the last generation of an iteration has evaluated candidates.
        last = inside[generations[inside] == generations[inside].max()]
        results.append(
            (
                end,
                _tau(predicted[inside], fitness[inside]),
                *_judge_choice(fitness[last], ids[last] > 0),
            )
        )
    columns: FloatMatrix = np.array(results, dtype=np.float64).reshape(-1, 5)
    return RunRanking(*columns.T)


def _tau(predicted: FloatVector, fitness: FloatVector) -> float:
    """Calculate Kendall's tau-b, which allows equal values.

    Args:
        predicted: The prediction for each candidate.
        fitness: The real fitness of each candidate.

    Returns:
        1 for the same order, -1 for the opposite one, and NaN if all values of one side
        are equal.
    """
    from scipy.stats import kendalltau

    if np.ptp(predicted) == 0 or np.ptp(fitness) == 0:
        return np.nan
    return float(kendalltau(predicted, fitness).statistic)


def _judge_choice(
    fitness: FloatVector, evaluated: BoolVector
) -> tuple[float, float, float]:
    """Count how many of the best candidates were evaluated.

    Args:
        fitness: The real fitness of each candidate.
        evaluated: Whether each of them was evaluated.

    Returns:
        How many were evaluated, how many of these are among the best ones, and how many a
        random choice would find on average. All are NaN if all or none were evaluated.
    """
    number = int(evaluated.sum())
    if number in (0, len(fitness)):
        return np.nan, np.nan, np.nan
    # Candidates that are as good as the last of the best ones count as best too.
    best = fitness <= np.sort(fitness)[number - 1]
    found = int((best & evaluated).sum())
    return number, found, number * int(best.sum()) / len(fitness)


def _median(values: Iterable[float]) -> float:
    """Calculate the median of all values that are not NaN, or NaN if there are none.

    Args:
        values: The values.
    """
    known = [value for value in values if not np.isnan(value)]
    return float(np.median(known)) if known else np.nan


def _mean(values: Iterable[float]) -> float:
    """Calculate the mean of all values that are not NaN, or NaN if there are none.

    Args:
        values: The values.
    """
    known = [value for value in values if not np.isnan(value)]
    return float(np.mean(known)) if known else np.nan
