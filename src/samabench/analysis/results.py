"""Collects the results of runs, one setup after another, for tables and plots."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from samabench.analysis.runs import FoundRuns, Run, UnusableRun
from samabench.analysis.setups import PARTS, Setup, differing_parts, label_components
from samabench.analysis.tables import count_text
from samabench.core.arrays import FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.errors import ComparisonError


@dataclass(frozen=True, slots=True, eq=False)
class SetupResult:
    """What the runs of one setup reached on one problem.

    Args:
        setup: The setup.
        names: What tells this setup from the others, by the part in which they differ.
        curves: The best objective value of each run after every evaluation, up to the
            common budget. A run that left a part of its budget unused keeps its last
            value.
        runs: The runs.
        left_out: How many runs of the setup cannot be used.
        final: The last value of each curve.
        median: The median of these values.
    """

    setup: Setup
    names: Mapping[str, str]
    curves: tuple[FloatVector, ...]
    runs: tuple[Run, ...]
    left_out: int
    final: FloatVector
    median: float

    def milliseconds(self) -> tuple[float | None, float | None, float | None]:
        """Calculate how long fitting, predicting and evaluating took for one evaluation.

        Returns:
            The median of the runs for each of them, or ``None`` if no run has that time.
        """
        fitting, predicting, evaluating = [], [], []
        for run in self.runs:
            milliseconds = 1000 / len(run.objectives)
            if run.surrogate_seconds is not None:
                fitting.append(run.surrogate_seconds.fit * milliseconds)
                predicting.append(run.surrogate_seconds.predict * milliseconds)
            if run.evaluation_seconds is not None:
                evaluating.append(run.evaluation_seconds * milliseconds)
        return _median(fitting), _median(predicting), _median(evaluating)


@dataclass(frozen=True, slots=True, eq=False)
class ProblemResults:
    """What all setups reached on one problem.

    Args:
        problem: The name of the problem.
        budget: The number of evaluations after which the setups are compared.
        maximized: Whether higher objective values are better.
        setups: The setups, the best one first.
        notes: What to know about the runs on this problem.
    """

    problem: str
    budget: int
    maximized: bool
    setups: tuple[SetupResult, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Results:
    """What all setups reached on all problems.

    Args:
        parts: The parts in which the setups differ.
        same: The names of the components that all setups share.
        problems: The results on each problem, sorted by its name.
        notes: What to know about all runs, such as those that were left out.
    """

    parts: tuple[str, ...]
    same: tuple[str, ...]
    problems: tuple[ProblemResults, ...]
    notes: tuple[str, ...]


def collect_results(found: FoundRuns) -> Results:
    """Collect the results of all setups.

    On each problem, all runs count up to the same number of evaluations, the smallest
    budget among them.

    Args:
        found: The runs.

    Raises:
        ComparisonError: If none of the runs can be used.
    """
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
    names = {
        s: {part: labels[part][getattr(s, part)] for part in parts} for s in setups
    }
    same = [getattr(setups[0], part).name for part in PARTS if part not in parts]
    problems = label_components(run.problem for run in found.runs)
    results = [
        _collect_on_problem(
            name,
            [run for run in found.runs if run.problem == problem],
            Counter(run.setup for run in left_out if run.problem == problem),
            names,
        )
        for problem, name in sorted(problems.items(), key=lambda item: item[1])
    ]
    notes = [_list_left_out(left_out)] if left_out else []
    return Results(
        parts,
        tuple(name for name in same if name != "none"),
        tuple(results),
        (*notes, *found.notes, *_version_notes(found.runs)),
    )


def _collect_on_problem(
    problem: str,
    runs: Sequence[Run],
    left_out: Mapping[Setup | None, int],
    names: Mapping[Setup, Mapping[str, str]],
) -> ProblemResults:
    """Collect the results of all setups on one problem.

    Args:
        problem: The name of the problem.
        runs: The runs on it that can be used.
        left_out: How many runs of each setup cannot be used.
        names: What tells each setup from the others, by part.
    """
    budget = min(run.budget for run in runs)
    grouped: dict[Setup, list[Run]] = defaultdict(list)
    for run in runs:
        grouped[run.setup].append(run)
    results = []
    for setup, of_setup in grouped.items():
        best = [run.best_objectives[:budget] for run in of_setup]
        curves = tuple(np.pad(c, (0, budget - len(c)), mode="edge") for c in best)
        final = np.array([curve[-1] for curve in curves])
        results.append(
            SetupResult(
                setup,
                names[setup],
                curves,
                tuple(of_setup),
                left_out.get(setup, 0),
                final,
                float(np.median(final)),
            )
        )
    maximized = runs[0].direction is ObjectiveDirection.MAXIMIZE
    sign = -1 if maximized else 1
    results.sort(key=lambda result: (sign * result.median, *result.names.values()))
    notes = []
    budgets = Counter(run.budget for run in runs)
    if len(budgets) > 1:
        counts = ", ".join(
            f"{count_text(number, 'run')} with {size}"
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
    return ProblemResults(problem, budget, maximized, tuple(results), tuple(notes))


def time_notes(one: ProblemResults) -> list[str]:
    """Say why the times of the runs on one problem cannot be compared.

    Args:
        one: The results on the problem.

    Returns:
        One text, or nothing if all runs worked under the same conditions.
    """
    return _list_differences(
        "The times cannot be compared directly, because the runs differ in:",
        "value",
        (
            (result.setup, {"budget": run.budget, **run.conditions})
            for result in one.setups
            for run in result.runs
        ),
    )


def _median(values: Sequence[float]) -> float | None:
    """Calculate the median, or ``None`` if there are no values.

    Args:
        values: The values.
    """
    return float(np.median(values)) if values else None


def _list_left_out(runs: Sequence[UnusableRun]) -> str:
    """List the runs that a comparison leaves out, with the reasons.

    Args:
        runs: The runs.
    """
    lines = [f"Left out: {count_text(len(runs), 'run')}"]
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
            f"The code of SAMAbench had uncommitted changes in {count_text(uncommitted, 'run')}."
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
        counts = [f"{v} in {count_text(len(by_value[v]), 'setup')}" for v in ordered]
        lines.append(f"   {name}: {', '.join(counts)}")
        uses = Counter(setup for setups in by_value.values() for setup in setups)
        mixed |= {setup for setup, number in uses.items() if number > 1}
    if mixed:
        lines.append(
            f"   more than one {what} within {count_text(len(mixed), 'setup')}"
        )
    return ["\n".join(lines)]
