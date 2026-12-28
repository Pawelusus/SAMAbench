"""Chooses some of the runs that were found."""

import json
from collections.abc import Iterable, Mapping
from typing import Any

from samabench.analysis.runs import FoundRuns, Run, UnusableRun
from samabench.analysis.setups import PARTS, Component, full_name, value_text
from samabench.errors import ComparisonError

# What a filter can be about: the problem and the parts of the setup, by name.
_Parts = Mapping[str, Component]


def filter_runs(found: FoundRuns, filters: str | Iterable[str]) -> FoundRuns:
    """Keep only the runs that filters ask for.

    A filter has the form ``PART=VALUE``, such as ``surrogate=rbf``, or
    ``PART.PARAMETER=VALUE``, such as ``archive_management.max_size=30``. The part is
    ``problem`` or a part of the setup. A function of COCO is found by its full name, such
    as ``problem=bbob_f21_i3_d10``, and ``problem=bbob`` finds all of them. Filters with the same text before the ``=`` are
    alternatives. All others must match together.

    Args:
        found: The runs to choose from.
        filters: One filter or several.

    Returns:
        The runs that match. An unusable run whose setup is unknown is always kept,
        because it could be one of them.

    Raises:
        ComparisonError: If a filter has another form, names an unknown part or matches
            no run, or if no run matches all of them together.
    """
    wanted: dict[str, list[str]] = {}
    texts = (filters,) if isinstance(filters, str) else tuple(filters)
    for text in texts:
        key, equals, value = text.partition("=")
        if not equals:
            raise ComparisonError(
                f"a filter has the form PART=VALUE or PART.PARAMETER=VALUE, not {text!r}"
            )
        part = key.partition(".")[0]
        if part not in ("problem", *PARTS):
            raise ComparisonError(
                f"unknown part {part!r} in the filter {text!r}; the parts are: "
                f"{', '.join(('problem', *PARTS))}"
            )
        wanted.setdefault(key, []).append(value)
    known: dict[Run | UnusableRun, _Parts] = {}
    everything: tuple[Run | UnusableRun, ...] = (*found.runs, *found.unusable)
    for run in everything:
        if run.problem is not None and run.setup is not None:
            parts = {part: getattr(run.setup, part) for part in PARTS}
            known[run] = {"problem": run.problem, **parts}
    left, used = known, ""
    for key, values in wanted.items():
        for value in values:
            # Also if an alternative matches: a misspelled value must not go unnoticed.
            if not any(_matches(parts, key, value) for parts in known.values()):
                raise _no_match(known.values(), key, value)
        kept = {
            run: parts
            for run, parts in left.items()
            if any(_matches(parts, key, value) for value in values)
        }
        if not kept:
            raise _no_match(left.values(), key, " or ".join(values), used)
        left = kept
        used += "".join(f" {key}={value}" for value in values)
    return FoundRuns(
        tuple(run for run in found.runs if run in left),
        tuple(run for run in found.unusable if run in left or run not in known),
        (*found.filters, *texts),
    )


def _matches(parts: _Parts, key: str, value: str) -> bool:
    """Decide whether a run matches one filter.

    Args:
        parts: The problem and the parts of the setup of the run.
        key: The text before the ``=``.
        value: The text after it.
    """
    part, dot, parameter = key.partition(".")
    component = parts[part]
    if not dot:
        return value in (component.name, full_name(component))
    if parameter not in component.parameters:
        return False
    wanted: Any
    try:
        wanted = json.loads(value)  # so that 0.10 finds 0.1
    except ValueError:
        wanted = value
    return component.parameters[parameter] in (value, wanted)


def _no_match(
    runs: Iterable[_Parts], key: str, value: str, used: str = ""
) -> ComparisonError:
    """Build the error for a filter that leaves no run.

    Args:
        runs: The problem and the parts of the setup of each run it could choose from.
        key: The text before the ``=``.
        value: The text after it.
        used: The filters that these runs already match, each after a space.
    """
    part, dot, parameter = key.partition(".")
    components = {parts[part] for parts in runs}
    kind, exist = "values", set(map(full_name, components))
    if dot:
        parameters = [component.parameters for component in components]
        exist = {value_text(p[parameter]) for p in parameters if parameter in p}
        if not exist:
            kind = "parameters"
            exist = {f"{part}.{name}" for names in parameters for name in names}
    matching = f" that matches{used}" if used else ""
    return ComparisonError(
        f"no run{matching} has {key}={value}; the {kind} found are: "
        f"{', '.join(sorted(exist)) or 'none'}"
    )
