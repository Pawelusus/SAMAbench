"""Compares the values of one part of the setup over groups that are equal in all others."""

import json
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from samabench.analysis.results import Results
from samabench.analysis.runs import Run
from samabench.analysis.statistics import (
    correct_p_values,
    count_wins,
    p_value_text,
    rank_sum_test,
)
from samabench.analysis.tables import Table, count_text
from samabench.core.arrays import FloatVector, IntVector
from samabench.errors import ComparisonError
from samabench.output.writers import PREDICTIONS_FILE

# The names of the components that a setup has for the compared parts.
Value = tuple[str, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Group:
    """The setups on one problem that differ in nothing but the compared parts.

    Args:
        shared: What they have in common, by name: the problem, and every other part in
            which the setups of the comparison differ.
        results: The results of the runs of each value. Lower is better.
    """

    shared: Mapping[str, str]
    results: dict[Value, FloatVector]


def find_groups(
    results: Results, parts: Sequence[str]
) -> tuple[list[Group], list[str]]:
    """Divide setups into groups that are equal in everything but some parts.

    Args:
        results: The results of all setups.
        parts: The parts to compare.

    Returns:
        The groups, and what to know about them: which values are never in a group with
        another one. These are in none of the groups.

    Raises:
        ComparisonError: If all setups have the same value, or no group has two of them.
    """
    found: dict[Value, Group] = {}
    for one in results.problems:
        sign = -1 if one.maximized else 1
        for result in one.setups:
            others = {p: name for p, name in result.names.items() if p not in parts}
            shared = {"problem": one.problem, **others}
            group = found.setdefault(tuple(shared.values()), Group(shared, {}))
            value = tuple(result.names.get(part, "") for part in parts)
            group.results[value] = sign * result.final
    values = dict.fromkeys(value for group in found.values() for value in group.results)
    for part, names in zip(parts, zip(*values, strict=True), strict=True):
        if len(set(names)) == 1:
            raise ComparisonError(f"all chosen runs have the same {part}")
    comparable = {
        value
        for group in found.values()
        if len(group.results) > 1
        for value in group.results
    }
    if not comparable:
        raise ComparisonError(
            f"no two setups differ only in {' and '.join(parts)}, so there is nothing to "
            "compare"
        )
    groups = [one for one in found.values() if comparable & one.results.keys()]
    alone = [name_value(value) for value in values if value not in comparable]
    if not alone:
        return groups, []
    return groups, [
        f"Left out, because no other setup differs from them only in "
        f"{' and '.join(parts)}: {', '.join(alone)}"
    ]


def all_values(groups: Iterable[Group]) -> list[Value]:
    """List every value that occurs in a group.

    Args:
        groups: The groups.
    """
    return list(dict.fromkeys(value for group in groups for value in group.results))


def average_places(
    groups: Iterable[Group], values: Collection[Value]
) -> tuple[dict[Value, float], list[Group]]:
    """Rank values by their medians in each group, and average their places.

    Args:
        groups: The groups.
        values: The values to rank.

    Returns:
        The average place of each value, the best one first, and the groups that were
        used, which are those with all of the values. Without such a group, both are empty.
    """
    from scipy.stats import rankdata

    used = [group for group in groups if group.results.keys() >= set(values)]
    if not used:
        return {}, []
    medians = [[np.median(group.results[value]) for value in values] for group in used]
    averages = rankdata(medians, axis=1).mean(axis=0).tolist()
    places = dict(zip(values, averages, strict=True))
    return dict(sorted(places.items(), key=lambda item: item[::-1])), used


def describe_groups(used: Sequence[Group], groups: Sequence[Group]) -> str:
    """Say how many groups were used, and what only they have in common.

    Args:
        used: The groups that were used, at least one.
        groups: All groups.

    Returns:
        A text such as ``12 of 36 groups, all with strategy=preselection``.
    """
    common = [
        f"{name}={value}"
        for name, value in used[0].shared.items()
        if all(group.shared[name] == value for group in used)
        and any(group.shared[name] != value for group in groups)
    ]
    with_these = f", all with {', '.join(common)}" if common else ""
    return f"{len(used)} of {count_text(len(groups), 'group')}{with_these}"


def explain_no_group(groups: Iterable[Group], values: Collection[Value]) -> str:
    """Say that no group has all values, and which ones are missing.

    Args:
        groups: The groups.
        values: The values that a group should have.
    """
    fullest = max(groups, key=lambda group: len(group.results.keys() & set(values)))
    missing = [name_value(value) for value in values if value not in fullest.results]
    return (
        f"No group has all {len(values)} of them. The fullest one lacks: "
        f"{', '.join(missing)}."
    )


def name_value(value: Value) -> str:
    """Write a value as text.

    Args:
        value: The value.
    """
    return " with ".join(value)


def compare_values(results: Results, part: str) -> tuple[list[Table], list[str]]:
    """Compare the values of a part, such as all surrogates.

    Args:
        results: The results of all setups.
        part: The part.

    Returns:
        The tables with the average places and with every two values, and what to know
        about them.

    Raises:
        ComparisonError: If there is nothing to compare.
    """
    groups, notes = find_groups(results, [part])
    values = all_values(groups)
    tables = []
    places, used = average_places(groups, values)
    if part == "surrogate":
        kinds = _surrogate_kinds(results, values)
        for kind, of_kind in kinds.items() if len(kinds) > 1 else ():
            _, used_by_kind = average_places(groups, of_kind)
            if len(of_kind) < 2:
                why = "there is only one"
            elif used_by_kind and used_by_kind == used:
                why = "it would use the same groups as the one with all surrogates"
            elif not used_by_kind:
                why = explain_no_group(groups, of_kind)
            else:
                tables.append(_places_table(groups, of_kind, part, kind))
                continue
            notes.append(f"There is no table for the {kind} surrogates alone: {why}")
    if places:
        label = "all together" if tables else ""
        tables.append(_places_table(groups, values, part, label))
    else:
        notes.append(
            f"There is no table with the average places of every {part}. "
            f"{explain_no_group(groups, values)}"
        )
    pairs, never = _pairs_tables(groups, values, part)
    if never:
        notes.append(
            "Never in the same group, so they cannot be compared:\n"
            + "\n".join(f"   {name_value(a)} and {name_value(b)}" for a, b in never)
        )
    return [*tables, *pairs], notes


def _places_table(
    groups: Sequence[Group], values: Collection[Value], part: str, label: str
) -> Table:
    """Build a table with average places.

    Args:
        groups: All groups.
        values: The values to rank. At least one group has all of them.
        part: The part they belong to.
        label: Which values these are, or an empty text if they are all.
    """
    places, used = average_places(groups, values)
    which = f", {label}" if label else ""
    return Table(
        "-".join(("by", part, "places", *label.split())),
        f"Average places by {part}{which} ({describe_groups(used, groups)})",
        ("Average place", part),
        "rl",
        tuple((f"{place:.2f}", name_value(value)) for value, place in places.items()),
    )


def _pairs_tables(
    groups: Sequence[Group], values: Iterable[Value], part: str
) -> tuple[list[Table], list[tuple[Value, Value]]]:
    """Compare every two values in all groups that have both.

    Args:
        groups: The groups.
        values: The values.
        part: The part they belong to.

    Returns:
        A table with the wins over all groups and, for several problems, one with the wins
        on each of them. After them, the pairs that are in no group together.
    """
    problems = sorted({group.shared["problem"] for group in groups})
    pairs, p_values, never = [], [], []
    for first, second in combinations(sorted(values), 2):
        both = [one for one in groups if {first, second} <= one.results.keys()]
        if not both:
            never.append((first, second))
            continue
        runs = [(one.results[first], one.results[second]) for one in both]
        wins = np.array([count_wins(a, b) for a, b in runs])
        sizes = np.array([len(a) * len(b) for a, b in runs])
        p_values.append(rank_sum_test(runs))
        # The value that won more comparisons stands first.
        if 2 * wins.sum() < sizes.sum():
            first, second = second, first
            wins = sizes - wins
        ahead = f"{np.count_nonzero(2 * wins > sizes)} of {len(both)}"
        on_problems = []
        for problem in problems:
            on_it = np.array([one.shared["problem"] == problem for one in both])
            on_problems.append(_share(wins[on_it], sizes[on_it]))
        names = name_value(first), name_value(second)
        pairs.append((names, len(both), _share(wins, sizes), ahead, on_problems))
    # Every pair has other names, so the names alone decide the order.
    tested = sorted(zip(pairs, correct_p_values(p_values), strict=True))
    tables = [
        Table(
            f"by-{part}-pairs",
            "How often does the first win against the second in the same group?",
            ("First", "Second", "Groups", "Wins of the first", "p", "Ahead in"),
            "llrrrr",
            tuple(
                (*names, str(number), share, p_value_text(p_value), ahead)
                for (names, number, share, ahead, _), p_value in tested
            ),
        )
    ]
    if len(problems) > 1:
        tables.append(
            Table(
                f"by-{part}-problems",
                "How often does the first win on each problem?",
                ("First", "Second", *problems),
                f"ll{'r' * len(problems)}",
                tuple((*names, *cells) for (names, *_, cells), _ in tested),
            )
        )
    return tables, never


def _share(wins: FloatVector, sizes: IntVector) -> str:
    """Write which share of the comparisons was won, such as ``66% (2390/3600)``.

    Args:
        wins: How many were won in each group.
        sizes: How many there were in each group.
    """
    total = int(sizes.sum())
    if total == 0:
        return "-"
    won = float(wins.sum())
    return f"{won / total:.0%} ({won:.10g}/{total})"


def _surrogate_kinds(
    results: Results, values: Iterable[Value]
) -> dict[str, list[Value]]:
    """Divide surrogates into those that predict fitness and those that give scores.

    Args:
        results: The results of all setups.
        values: The names of the surrogates.

    Returns:
        The surrogates of each kind that occurs. One whose runs have no predictions
        belongs to none.
    """
    runs: dict[Value, list[Run]] = defaultdict(list)
    for one in results.problems:
        for result in one.setups:
            runs[(result.names["surrogate"],)] += result.runs
    kinds: dict[str, list[Value]] = {"regression": [], "classification": []}
    for value in values:
        kind = _surrogate_kind(runs[value])
        if kind is not None:
            kinds[kind].append(value)
    return {kind: names for kind, names in kinds.items() if names}


def _surrogate_kind(runs: Iterable[Run]) -> str | None:
    """Find out from its first prediction what a surrogate predicts.

    Args:
        runs: The runs with this surrogate.

    Returns:
        ``regression``, ``classification``, or ``None`` if no run has a prediction.
    """
    for run in runs:
        try:
            with (run.folder / PREDICTIONS_FILE).open(encoding="utf-8") as lines:
                first = json.loads(next(lines))
        except (OSError, StopIteration):
            continue
        return "regression" if first["predicted_score"] is None else "classification"
    return None
