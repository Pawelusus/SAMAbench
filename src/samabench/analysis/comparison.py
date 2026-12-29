"""Compares setups by the results of their runs."""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from samabench.analysis.groups import compare_values
from samabench.analysis.ranking import SetupRanking, rank_setups
from samabench.analysis.results import (
    ProblemResults,
    Results,
    SetupResult,
    collect_results,
    time_notes,
)
from samabench.analysis.runs import FoundRuns
from samabench.analysis.setups import PARTS
from samabench.analysis.statistics import (
    SIGNIFICANT,
    PairTests,
    compare_pairs,
    explain_friedman_test,
    explain_too_few_runs,
    p_value_text,
)
from samabench.analysis.tables import Table, count_text, number_text
from samabench.core.arrays import FloatVector
from samabench.errors import ComparisonError, IssueCode, OutputError

TARGET_RULES = ("median", "weakest")


@dataclass(frozen=True, slots=True)
class ProblemComparison:
    """The comparison of all setups on one problem, or on all of them together.

    Args:
        problem: The name of the problem, ``all problems``, or a text such as
            ``by surrogate`` if the values of one part were compared.
        head: What was compared, by the name of each piece of information.
        tables: The tables.
        notes: What to know when reading them.
    """

    problem: str
    head: Mapping[str, str]
    tables: tuple[Table, ...]
    notes: tuple[str, ...]

    def __str__(self) -> str:
        """Write everything as text."""
        width = max(map(len, self.head)) + 4
        head = "\n".join(
            f"{f'{name}:':<{width}}{is_}" for name, is_ in self.head.items()
        )
        tables = [
            f"{number}. {table.title}\n\n{table}"
            for number, table in enumerate(self.tables, start=1)
        ]
        first = "\n\n".join((self.problem.upper(), head))
        return "\n\n\n".join((first, *tables, *self.notes))


@dataclass(frozen=True, slots=True)
class Comparison:
    """The comparison of setups on one or more problems. ``str()`` gives it as text.

    Args:
        problems: The comparison on each problem. It is empty if the values of one part
            were compared.
        all_problems: The average places over the problems, or ``None`` if there is only one
            problem. If the values of one part were compared, it has all tables.
        notes: What to know about all of them, such as the runs that were left out.
    """

    problems: tuple[ProblemComparison, ...]
    all_problems: ProblemComparison | None
    notes: tuple[str, ...]

    def __str__(self) -> str:
        """Write everything as text."""
        sections = list(map(str, self.problems))
        if self.all_problems is not None:
            sections.append(str(self.all_problems))
        if self.notes:
            sections.append("\n\n".join(("NOTES", *self.notes)))
        return "\n\n\n\n".join(sections)

    def write_latex(self, folder: str | Path) -> tuple[Path, ...]:
        """Write every table to a file of its own, such as ``sphere-results.tex``.

        Args:
            folder: Where the files go. It is created if it is missing. Files with the
                same names are replaced.

        Returns:
            The files.

        Raises:
            OutputError: If a file cannot be written.
        """
        named = [
            (re.sub(r"[^\w.-]+", "-", one.problem).strip("-") + "-", one)
            for one in self.problems
        ]
        if self.all_problems is not None:
            named.append(("", self.all_problems))
        files = {}
        for start, one in named:
            for table in one.tables:
                comments = [f"{one.problem}: {table.title}"]
                comments += [f"{name}: {value}" for name, value in one.head.items()]
                files[Path(folder, f"{start}{table.name}.tex")] = table.latex(comments)
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
            for file, text in files.items():
                file.write_text(text, encoding="utf-8")
        except OSError as exc:
            raise OutputError(
                IssueCode.OUTPUT_ERROR, f"cannot write the tables to {folder}: {exc}"
            ) from exc
        return tuple(files)


def compare(
    found: FoundRuns,
    *,
    by: str | None = None,
    target: str = "median",
    pairs: bool = False,
    times: bool = False,
    ranking: bool = False,
) -> Comparison:
    """Compare setups by the best objective values that their runs found.

    On each problem, all runs are compared after the same number of evaluations, the
    smallest budget among them. Every setup is tested against every other with the exact
    Wilcoxon rank-sum test, and the p-values are corrected with the method of Holm.

    Args:
        found: The runs to compare, from ``read_runs`` or ``filter_runs``.
        by: A part of the setup, such as ``surrogate``. The tables then compare its values
            and not whole setups, always in setups that are equal in everything else. The
            other options have to keep their defaults.
        target: How the target is chosen that a run should reach: ``median`` for the
            median of the results of all setups, or ``weakest`` for the worst of them. The
            result of a setup is the median of its runs.
        pairs: Whether to add a table that compares every setup with every other. Without
            it, only the tests of the first setup are shown.
        times: Whether to add a table that says how long the runs worked on fitting,
            predicting and evaluating.
        ranking: Whether to add a table that says how well the surrogates ranked the
            candidates. It needs the values that ``calculate_fitness`` saves.

    Returns:
        The tables for each problem, the average places over all problems, and notes.

    Raises:
        ComparisonError: If there is no such rule or part, an option does not fit to the
            others, no two setups differ only in the part, or none of the runs can be used.
    """
    if target not in TARGET_RULES:
        raise ComparisonError(
            f"unknown rule {target!r} for the target; the rules are: "
            f"{', '.join(TARGET_RULES)}"
        )
    if by is not None:
        if by not in PARTS:
            raise ComparisonError(
                f"unknown part {by!r}; possible are: {', '.join(PARTS)}"
            )
        if target != "median" or pairs or times or ranking:
            raise ComparisonError(
                f"a comparison by {by} has tables of its own, so it cannot be combined with "
                "target, pairs, times or ranking"
            )
    results = collect_results(found)
    head = {
        "Filter": ", ".join(found.filters),
        "The same in all": ", ".join(results.same),
    }
    head = {name: value for name, value in head.items() if value}
    if by is not None:
        return _compare_by_part(results, by, head)
    comparisons = [
        _compare_on_problem(one, results.parts, head, target, pairs, times, ranking)
        for one in results.problems
    ]
    several = len(results.problems) > 1
    return Comparison(
        tuple(comparisons),
        _compare_places(results, head) if several else None,
        results.notes,
    )


def _compare_by_part(
    results: Results, part: str, head: Mapping[str, str]
) -> Comparison:
    """Compare the values of one part of the setup.

    Args:
        results: The results of all setups.
        part: The part.
        head: What to say above the tables, besides the problems and budgets.
    """
    tables, notes = compare_values(results, part)
    budgets = sorted({one.budget for one in results.problems})
    after = " or ".join(map(str, budgets))
    about = {
        "Compared": f"the values of {part}, in setups that are equal in all other parts",
        "Compared after": f"{after} evaluations",
        "Problems": ", ".join(one.problem for one in results.problems),
        **head,
    }
    on_problems = [f"{o.problem}: {note}" for o in results.problems for note in o.notes]
    return Comparison(
        (),
        ProblemComparison(f"by {part}", about, tuple(tables), tuple(notes)),
        (*on_problems, *results.notes),
    )


def _compare_on_problem(
    one: ProblemResults,
    parts: tuple[str, ...],
    head: Mapping[str, str],
    rule: str,
    pairs: bool,
    times: bool,
    ranking: bool,
) -> ProblemComparison:
    """Compare all setups on one problem.

    Args:
        one: The results on the problem.
        parts: The parts in which the setups differ.
        head: What to say above the tables, besides the numbers of this problem.
        rule: How the target is chosen.
        pairs: Whether to add the table with every setup against every other.
        times: Whether to add the table with the times.
        ranking: Whether to add the table about the ranking of candidates.
    """
    # Turned around for a maximized problem, so that lower is always better.
    sign = -1 if one.maximized else 1
    medians = np.array([result.median for result in one.setups])
    digits = _digits(medians)
    target = float(np.median(medians) if rule == "median" else medians[-1])
    size = len(one.setups)
    about = {
        "Compared after": count_text(one.budget, "evaluation"),
        "Setups": str(size),
    }
    described = f"{number_text(target, digits)}, rule: {rule}"
    tables = [
        _results_table(parts, one.setups, sign, digits),
        _target_table(parts, one.setups, sign, target, described),
    ]
    notes = list(one.notes)
    if size > 1:
        about["Comparisons"] = (
            f"{size * (size - 1) // 2} (every setup with every other)"
        )
        tests = compare_pairs([sign * result.final for result in one.setups])
        tables.insert(1, _comparison_table(parts, one.setups, tests))
        if pairs:
            tables.append(_pairs_table(parts, one.setups, tests))
    else:
        notes.append("There is only one setup, so there is nothing to compare it with.")
    if times:
        tables.append(_times_table(parts, one.setups))
        notes += time_notes(one)
    if ranking:
        rankings, about_ranking = rank_setups(one)
        if rankings:
            tables.append(_ranking_table(parts, one.setups, rankings))
        notes += about_ranking
    return ProblemComparison(
        one.problem, {**about, **head}, tuple(tables), tuple(notes)
    )


def _compare_places(results: Results, head: Mapping[str, str]) -> ProblemComparison:
    """Compare the places of the setups over all problems.

    Args:
        results: The results on more than one problem.
        head: What to say above the table, besides the numbers of problems and setups.
    """
    names = {one.setup: one.names for each in results.problems for one in each.setups}
    # Turned around for a maximized problem, so that lower is always better.
    medians = {
        each.problem: {
            one.setup: -one.median if each.maximized else one.median
            for one in each.setups
        }
        for each in results.problems
    }
    complete, notes = [], []
    for setup, name in names.items():
        if missing := [each for each in medians if setup not in medians[each]]:
            notes.append(
                f"   {', '.join(name.values())}: no runs on {', '.join(missing)}"
            )
        else:
            complete.append(setup)
    if notes:
        notes = ["\n".join(["Setups that did not run on every problem:", *notes])]
    tables = []
    if len(complete) > 1:
        from scipy.stats import rankdata

        values = [[on_one[setup] for setup in complete] for on_one in medians.values()]
        places = rankdata(values, axis=1)
        rows = sorted(
            (float(average), tuple(names[setup].values()))
            for average, setup in zip(places.mean(axis=0), complete, strict=True)
        )
        tables.append(
            Table(
                "average-places",
                "Average places (1 is the best)",
                ("Average place", *results.parts),
                f"r{'l' * len(results.parts)}",
                tuple((f"{average:.2f}", *name) for average, name in rows),
                explain_friedman_test(places),
            )
        )
    else:
        notes.append(
            "There are no average places, because they need at least two setups that ran on "
            "every problem."
        )
    about = {"Problems": str(len(medians)), "Setups": str(len(complete)), **head}
    return ProblemComparison("all problems", about, tuple(tables), tuple(notes))


def _results_table(
    parts: tuple[str, ...], results: Sequence[SetupResult], sign: int, digits: int
) -> Table:
    """Build the table with the best values at the end.

    Args:
        parts: The headings of the columns that name a setup.
        results: The setups, the best one first.
        sign: 1 if lower is better, -1 if higher is better.
        digits: How many digits a number shows.
    """
    medians = [result.median for result in results]
    rows = []
    for result in results:
        # Equal medians share the average of their places.
        first = medians.index(result.median) + 1
        place = first + (medians.count(result.median) - 1) / 2
        lower, upper = np.quantile(result.final, (0.25, 0.75))
        left_out = f" ({result.left_out} left out)" if result.left_out else ""
        rows.append(
            (
                f"{place:g}",
                *result.names.values(),
                f"{len(result.final)}{left_out}",
                number_text(result.median, digits),
                f"{number_text(lower, digits)} to {number_text(upper, digits)}",
            )
        )
    return Table(
        "results",
        f"Final results ({'lower' if sign == 1 else 'higher'} is better)",
        ("Place", *parts, "Runs", "Median", "Middle half of the runs"),
        f"r{'l' * len(parts)}rrr",
        tuple(rows),
    )


def _comparison_table(
    parts: tuple[str, ...], results: Sequence[SetupResult], tests: PairTests
) -> Table:
    """Build the table that compares the first setup with each other one.

    Args:
        parts: The headings of the columns that name a setup.
        results: The setups, the best one first.
        tests: The tests of all setups against each other.
    """
    first = results[0]
    rows = []
    for number, other in enumerate(results[1:], start=1):
        difference = other.median - first.median
        comparisons = len(first.final) * len(other.final)
        wins, p_value = tests.wins[0, number], tests.p_values[0, number]
        rows.append(
            (
                *other.names.values(),
                f"{'+' if difference > 0 else ''}{number_text(difference, 3)}",
                f"{wins / comparisons:.0%} ({wins:.10g}/{comparisons})",
                p_value_text(p_value),
                "yes" if p_value < SIGNIFICANT else "no",
            )
        )
    return Table(
        "comparison",
        "Is the first setup really better? "
        f"({', '.join(first.names.values())} against each other one)",
        (*parts, "Difference", "Wins of the first", "p", "Significant"),
        f"{'l' * len(parts)}rrrr",
        tuple(rows),
        explain_too_few_runs([len(result.final) for result in results]),
    )


def _pairs_table(
    parts: tuple[str, ...], results: Sequence[SetupResult], tests: PairTests
) -> Table:
    """Build the table that compares every setup with every other.

    Args:
        parts: The headings of the columns that name a setup.
        results: The setups, the best one first.
        tests: The tests of all setups against each other.
    """
    numbers = [str(number) for number in range(1, len(results) + 1)]
    rows = []
    for row, one in enumerate(results):
        cells = [
            f"{tests.wins[row, column] / (len(one.final) * len(other.final)):.0%} "
            f"{p_value_text(tests.p_values[row, column])}"
            for column, other in enumerate(results)
        ]
        cells[row] = "-"
        rows.append((numbers[row], *one.names.values(), *cells))
    return Table(
        "pairs",
        "How often does each setup win against each other one? (wins of the row, and p)",
        ("No.", *parts, *numbers),
        f"r{'l' * len(parts)}{'r' * len(results)}",
        tuple(rows),
    )


def _target_table(
    parts: tuple[str, ...],
    results: Iterable[SetupResult],
    sign: int,
    target: float,
    described: str,
) -> Table:
    """Build the table that says how often and how fast a target was reached.

    Args:
        parts: The headings of the columns that name a setup.
        results: The setups, the best one first.
        sign: 1 if lower is better, -1 if higher is better.
        target: The objective value to reach.
        described: The target and its rule, for the title.
    """
    rows = []
    for result in results:
        reached = [sign * curve <= sign * target for curve in result.curves]
        evaluations = [int(np.argmax(hits)) + 1 for hits in reached if hits.any()]
        rows.append(
            (
                *result.names.values(),
                f"{len(evaluations)} of {len(reached)}",
                f"{np.mean(evaluations):.0f}" if evaluations else "-",
            )
        )
    return Table(
        "target",
        f"How often and how fast was the target reached? (target: {described})",
        (*parts, "Reached", "Average evaluations"),
        f"{'l' * len(parts)}rr",
        tuple(rows),
    )


def _times_table(parts: tuple[str, ...], results: Iterable[SetupResult]) -> Table:
    """Build the table with the times, each one the median of the runs.

    Args:
        parts: The headings of the columns that name a setup.
        results: The setups, the best one first.
    """
    rows = []
    for result in results:
        fitting, predicting, evaluating = result.milliseconds()
        rows.append(
            (
                *result.names.values(),
                "-" if fitting is None else number_text(fitting, 3),
                "-" if predicting is None else number_text(predicting, 3),
                "not saved" if evaluating is None else number_text(evaluating, 3),
            )
        )
    return Table(
        "times",
        "How long did the runs take? (milliseconds per evaluation, over the whole run)",
        (*parts, "Fitting", "Predicting", "Evaluating"),
        f"{'l' * len(parts)}rrr",
        tuple(rows),
    )


def _ranking_table(
    parts: tuple[str, ...],
    results: Iterable[SetupResult],
    rankings: Iterable[SetupRanking],
) -> Table:
    """Build the table that says how well the surrogates ranked candidates.

    Args:
        parts: The headings of the columns that name a setup.
        results: The setups, the best one first.
        rankings: The rankings of those that have one.
    """
    by_setup = {ranking.result.setup: ranking for ranking in rankings}
    rows = []
    for result in results:
        cells = ("-", "-", "-")
        if ranking := by_setup.get(result.setup):
            tau, (found, evaluated, at_random) = ranking.tau(), ranking.choice()
            cells = (
                "-" if np.isnan(tau) else f"{tau:.2f}",
                "-" if np.isnan(found) else f"{found:.1f} of {evaluated:.4g}",
                "-" if np.isnan(found) else f"{at_random:.1f}",
            )
        rows.append((*result.names.values(), *cells))
    return Table(
        "ranking",
        "How well did the surrogates rank the candidates?",
        (*parts, "Kendall's tau", "Best ones evaluated", "At random"),
        f"{'l' * len(parts)}rrr",
        tuple(rows),
    )


def _digits(medians: FloatVector) -> int:
    """Choose how many digits numbers show, so that different medians look different.

    Args:
        medians: The medians of all setups.

    Returns:
        3 digits, or up to 8 if they are needed.
    """
    different = set(medians.tolist())
    for digits in range(3, 8):
        if len({number_text(value, digits) for value in different}) == len(different):
            return digits
    return 8
