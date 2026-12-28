"""Compares setups by the results of their runs."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from samabench.analysis.runs import FoundRuns, Run, UnusableRun
from samabench.analysis.setups import PARTS, Setup, differing_parts, label_components
from samabench.analysis.tables import Table
from samabench.core.arrays import FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.errors import ComparisonError, IssueCode, OutputError

TARGET_RULES = ("median", "weakest")


@dataclass(frozen=True, slots=True)
class ProblemComparison:
    """The comparison of all setups on one problem.

    Args:
        problem: The name of the problem.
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
        problems: The comparison on each problem.
        notes: What to know about all of them, such as the runs that were left out.
    """

    problems: tuple[ProblemComparison, ...]
    notes: tuple[str, ...]

    def __str__(self) -> str:
        """Write everything as text."""
        sections = list(map(str, self.problems))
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
        files = {}
        for one in self.problems:
            name = re.sub(r"[^\w.-]+", "-", one.problem).strip("-")
            for table in one.tables:
                comments = [f"{one.problem}: {table.title}"]
                comments += [f"{name}: {value}" for name, value in one.head.items()]
                files[Path(folder, f"{name}-{table.name}.tex")] = table.latex(comments)
        try:
            Path(folder).mkdir(parents=True, exist_ok=True)
            for file, text in files.items():
                file.write_text(text, encoding="utf-8")
        except OSError as exc:
            raise OutputError(
                IssueCode.OUTPUT_ERROR, f"cannot write the tables to {folder}: {exc}"
            ) from exc
        return tuple(files)


@dataclass(frozen=True, slots=True, eq=False)
class _Result:
    """What the runs of one setup reached on one problem.

    Args:
        names: What tells this setup from the others, one text for each differing part.
        curves: The best objective value of each run after every evaluation, up to the
            common budget.
        runs: The runs.
        left_out: How many runs of the setup cannot be used.
        final: The last value of each curve.
        median: The median of these values.
    """

    names: tuple[str, ...]
    curves: tuple[FloatVector, ...]
    runs: tuple[Run, ...]
    left_out: int
    final: FloatVector
    median: float


def compare(
    found: FoundRuns, *, target: str = "median", times: bool = False
) -> Comparison:
    """Compare setups by the best objective values that their runs found.

    On each problem, all runs are compared after the same number of evaluations, the
    smallest budget among them.

    Args:
        found: The runs to compare, from ``read_runs`` or ``filter_runs``.
        target: How the target is chosen that a run should reach: ``median`` for the
            median of the results of all setups, or ``weakest`` for the worst of them. The
            result of a setup is the median of its runs.
        times: Whether to add a table that says how long the runs worked on fitting,
            predicting and evaluating.

    Returns:
        The tables for each problem, and notes.

    Raises:
        ComparisonError: If there is no such rule, or none of the runs can be used.
    """
    if target not in TARGET_RULES:
        raise ComparisonError(
            f"unknown rule {target!r} for the target; the rules are: "
            f"{', '.join(TARGET_RULES)}"
        )
    usable = {(run.problem, run.setup, run.seed) for run in found.runs}
    # An attempt that failed does not count if the same run was finished later.
    left_out = [
        run
        for run in found.unusable
        if (run.problem, run.setup, run.seed) not in usable
    ]
    if not usable:
        raise ComparisonError(f"no run can be used. {_list_left_out(left_out)}")
    setups = list(dict.fromkeys(run.setup for run in found.runs))
    parts = differing_parts(setups)
    labels = {
        part: label_components(getattr(s, part) for s in setups) for part in parts
    }
    names = {s: tuple(labels[part][getattr(s, part)] for part in parts) for s in setups}
    same = [getattr(setups[0], part).name for part in PARTS if part not in parts]
    head = {
        "Filter": ", ".join(found.filters),
        "The same in all": ", ".join(name for name in same if name != "none"),
    }
    problems = label_components(run.problem for run in found.runs)
    comparisons = [
        _compare_on_problem(
            name,
            [run for run in found.runs if run.problem == problem],
            [run for run in left_out if run.problem == problem],
            (parts, names),
            head,
            target,
            times,
        )
        for problem, name in sorted(problems.items(), key=lambda item: item[1])
    ]
    notes = [_list_left_out(left_out)] if left_out else []
    return Comparison(
        tuple(comparisons), (*notes, *found.notes, *_version_notes(found.runs))
    )


def _compare_on_problem(
    problem: str,
    runs: Sequence[Run],
    left_out: Iterable[UnusableRun],
    naming: tuple[tuple[str, ...], Mapping[Setup, tuple[str, ...]]],
    head: Mapping[str, str],
    rule: str,
    times: bool,
) -> ProblemComparison:
    """Compare all setups on one problem.

    Args:
        problem: The name of the problem.
        runs: The runs on it that can be used.
        left_out: The runs on it that cannot be used.
        naming: The parts that differ, and what each setup has there.
        head: What to say above the tables, if it is not empty.
        rule: How the target is chosen.
        times: Whether to add the table with the times.
    """
    parts, names = naming
    budget = min(run.budget for run in runs)
    grouped: dict[Setup, list[Run]] = defaultdict(list)
    for run in runs:
        grouped[run.setup].append(run)
    missing = Counter(run.setup for run in left_out)
    results = []
    for setup, of_setup in grouped.items():
        curves = tuple(run.best_objectives[:budget] for run in of_setup)
        final = np.array([curve[-1] for curve in curves])
        median = float(np.median(final))
        results.append(
            _Result(
                names[setup], curves, tuple(of_setup), missing[setup], final, median
            )
        )
    maximized = runs[0].direction is ObjectiveDirection.MAXIMIZE
    # Turned around for a maximized problem, so that lower is always better.
    sign = -1 if maximized else 1
    results.sort(key=lambda result: (sign * result.median, result.names))
    medians = np.array([result.median for result in results])
    digits = _digits(medians)
    target = float(np.median(medians) if rule == "median" else medians[-1])
    notes = []
    budgets = Counter(run.budget for run in runs)
    if len(budgets) > 1:
        counts = ", ".join(
            f"{_count(number, 'run')} with {size}"
            for size, number in sorted(budgets.items(), reverse=True)
        )
        shortest = [str(run.folder) for run in runs if run.budget == budget]
        more = f" and {len(shortest) - 5} more" if len(shortest) > 5 else ""
        notes.append(
            f"The runs have different budgets: {counts} evaluations. All are compared "
            f"after {budget}. The shortest: {', '.join(shortest[:5])}{more}"
        )
    sizes = {len(of_setup) for of_setup in grouped.values()}
    if len(sizes) > 1:
        notes.append(
            f"The setups have different numbers of runs, from {min(sizes)} to {max(sizes)}."
        )
    head = {
        "Compared after": _count(budget, "evaluation"),
        "Setups": str(len(results)),
        **{name: value for name, value in head.items() if value},
    }
    tables = [
        _results_table(parts, results, sign, digits),
        _target_table(
            parts, results, sign, target, f"{_text(target, digits)}, rule: {rule}"
        ),
    ]
    if times:
        tables.append(_times_table(parts, results))
        notes += _list_differences(
            "The times cannot be compared directly, because the runs differ in:",
            "value",
            ((run.setup, {"budget": run.budget, **run.conditions}) for run in runs),
        )
    return ProblemComparison(problem, head, tuple(tables), tuple(notes))


def _results_table(
    parts: tuple[str, ...], results: Sequence[_Result], sign: int, digits: int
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
                *result.names,
                f"{len(result.final)}{left_out}",
                _text(result.median, digits),
                f"{_text(lower, digits)} to {_text(upper, digits)}",
            )
        )
    return Table(
        "results",
        f"Final results ({'lower' if sign == 1 else 'higher'} is better)",
        ("Place", *parts, "Runs", "Median", "Middle half of the runs"),
        f"r{'l' * len(parts)}rrr",
        tuple(rows),
    )


def _target_table(
    parts: tuple[str, ...],
    results: Iterable[_Result],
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
                *result.names,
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


def _times_table(parts: tuple[str, ...], results: Iterable[_Result]) -> Table:
    """Build the table with the times, each one the median of the runs.

    Args:
        parts: The headings of the columns that name a setup.
        results: The setups, the best one first.
    """
    rows = []
    for result in results:
        fitting, predicting, evaluating = [], [], []
        for run in result.runs:
            milliseconds = 1000 / len(run.objectives)
            if run.surrogate_seconds is not None:
                fitting.append(run.surrogate_seconds.fit * milliseconds)
                predicting.append(run.surrogate_seconds.predict * milliseconds)
            if run.evaluation_seconds is not None:
                evaluating.append(run.evaluation_seconds * milliseconds)
        rows.append(
            (
                *result.names,
                _text(float(np.median(fitting)), 3) if fitting else "-",
                _text(float(np.median(predicting)), 3) if predicting else "-",
                _text(float(np.median(evaluating)), 3) if evaluating else "not saved",
            )
        )
    return Table(
        "times",
        "How long did the runs take? (milliseconds per evaluation, over the whole run)",
        (*parts, "Fitting", "Predicting", "Evaluating"),
        f"{'l' * len(parts)}rrr",
        tuple(rows),
    )


def _list_left_out(runs: Sequence[UnusableRun]) -> str:
    """List the runs that a comparison leaves out, with the reasons.

    Args:
        runs: The runs.
    """
    lines = [f"Left out: {_count(len(runs), 'run')}"]
    return "\n".join([*lines, *(f"   {run.folder}: {run.reason}" for run in runs)])


def _version_notes(runs: Iterable[Run]) -> list[str]:
    """Say which runs were made with different software.

    Args:
        runs: All runs of the comparison.

    Returns:
        One text for each thing that differs. A package that is missing in some runs is
        no difference.
    """
    runs = list(runs)
    notes = _list_differences(
        "The runs were made with different versions:",
        "version",
        ((run.setup, run.versions) for run in runs),
    )
    if uncommitted := sum(run.uncommitted_changes for run in runs):
        notes.append(
            f"The code of SAMAbench had uncommitted changes in {_count(uncommitted, 'run')}."
        )
    return notes


def _list_differences(
    heading: str, what: str, found: Iterable[tuple[Setup, Mapping[str, str | int]]]
) -> list[str]:
    """List what is not the same in all runs, and in how many setups it has which value.

    Args:
        heading: The first line.
        what: The word for one value.
        found: The setup of each run, and its values by name. A name that is missing in
            some runs is no difference.

    Returns:
        One text, or nothing if there is no difference.
    """
    users: dict[str, dict[str | int, set[Setup]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for setup, values in found:
        for name, value in values.items():
            users[name][value].add(setup)
    different = {name: values for name, values in users.items() if len(values) > 1}
    if not different:
        return []
    lines = [heading]
    mixed: set[Setup] = set()
    for name, by_value in different.items():
        # Numbers come first, because they cannot be sorted together with text.
        ordered = sorted(by_value, key=lambda value: (isinstance(value, str), value))
        counts = [f"{v} in {_count(len(by_value[v]), 'setup')}" for v in ordered]
        lines.append(f"   {name}: {', '.join(counts)}")
        uses = Counter(setup for setups in by_value.values() for setup in setups)
        mixed |= {setup for setup, number in uses.items() if number > 1}
    if mixed:
        lines.append(f"   more than one {what} within {_count(len(mixed), 'setup')}")
    return ["\n".join(lines)]


def _digits(medians: FloatVector) -> int:
    """Choose how many digits numbers show, so that different medians look different.

    Args:
        medians: The medians of all setups.

    Returns:
        3 digits, or up to 8 if they are needed.
    """
    different = set(medians.tolist())
    for digits in range(3, 8):
        if len({_text(value, digits) for value in different}) == len(different):
            return digits
    return 8


def _text(value: float, digits: int) -> str:
    """Write a number with a fixed number of digits, not counting zeros at its beginning.

    Args:
        value: The number.
        digits: How many digits to show. A number below a million never shows fewer digits
            than it has before the decimal point.
    """
    if 10**digits <= abs(value) < 1e6:
        return f"{value:.0f}"
    return f"{value:#.{digits}g}".rstrip(".")


def _count(number: int, what: str) -> str:
    """Write a number of things, such as ``1 run`` or ``2 runs``.

    Args:
        number: How many there are.
        what: The word for one of them.
    """
    return f"{number} {what}{'' if number == 1 else 's'}"
