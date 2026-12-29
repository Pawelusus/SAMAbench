"""Decides what every setup looks like in a plot."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, cycle
from typing import TypeVar

from samabench.analysis.setups import Component, Setup, label_components

T = TypeVar("T")
LineStyle = str | tuple[int, tuple[float, ...]]

# The colours of the surrogates in all plots. A new surrogate can get an entry here. Without
# one, it gets a free colour, which can be another one in the next plot. The first four are
# easy to tell apart for people with colour blindness too.
SURROGATE_COLORS = {
    "tabicl": "#257de0",
    "tabpfn": "#f2a600",
    "tabicl_classifier": "#008a17",
    "tabpfn_classifier": "#ee7fac",
    "rbf": "#ec4647",
    "kriging": "#6a4ce2",
    "svc": "#00b894",
    "random_forest": "#f47230",
    "none": "#1a1a1a",
}
_OTHER_COLORS = ("#7d1140", "#0b5e63", "#b9a3f2")
_COLORS = (*SURROGATE_COLORS.values(), *_OTHER_COLORS)
# Lengths of dashes and gaps, after the offset at which they start. The gaps are short, so
# that the lines stay easy to follow.
_LINES: tuple[LineStyle, ...] = (
    "solid",
    (0, (5, 1.5)),
    (0, (2, 1)),
    (0, (7, 1.5, 1.5, 1.5)),
    (0, (4, 1.5, 1.5, 1.5, 1.5, 1.5)),
    (0, (10, 3)),
    (0, (1, 2)),
    (0, (10, 2, 3, 2)),
)
_FILLINGS = ("full", "none", "left", "bottom", "right", "top")
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "p", "h")


@dataclass(frozen=True, slots=True)
class Look:
    """What a setup looks like in a plot, in the words of matplotlib.

    Args:
        color: The colour of its line and its markers.
        line: The style of its line.
        marker: The shape of its markers.
        filling: Which part of its markers is filled.
    """

    color: str
    line: LineStyle
    marker: str
    filling: str


def choose_looks(setups: Collection[Setup], parts: Sequence[str]) -> dict[Setup, Look]:
    """Choose what every setup looks like.

    The colour shows the surrogate, the style of the line the strategy, the filling of the
    marker the optimizer, and the shape of the marker the rest. If the surrogate does not
    tell the setups apart, every setup has a colour of its own. If a part has more values
    than there are looks for it, the looks start again.

    Args:
        setups: All setups in the plots.
        parts: The parts that tell them apart, in the order of ``PARTS``. It can be empty.
    """
    parts = parts or ("surrogate",)
    labels = {
        part: label_components(getattr(setup, part) for setup in setups)
        for part in parts
    }

    def assign(shown: Sequence[str], looks: Sequence[T]) -> dict[Setup, T]:
        """Give every combination of values of some parts one of the looks.

        Args:
            shown: The parts.
            looks: The looks, in the order in which they are used.
        """
        values = {
            setup: tuple(labels[part][getattr(setup, part)] for part in shown)
            for setup in setups
        }
        look_of = dict(zip(sorted(set(values.values())), cycle(looks), strict=False))
        return {setup: look_of[value] for setup, value in values.items()}

    if "surrogate" in parts:
        color = assign(["surrogate"], _surrogate_colors(labels["surrogate"]))
    else:
        color = assign(parts, _COLORS)
    line = assign([part for part in parts if part == "strategy"], _LINES)
    filling = assign([part for part in parts if part == "optimizer"], _FILLINGS)
    others = [
        part for part in parts if part not in ("surrogate", "strategy", "optimizer")
    ]
    marker = assign(others, _MARKERS)
    return {
        setup: Look(color[setup], line[setup], marker[setup], filling[setup])
        for setup in setups
    }


def _surrogate_colors(labels: Mapping[Component, str]) -> list[str]:
    """Choose a colour for every surrogate.

    Args:
        labels: The names of the surrogates in the plots.

    Returns:
        The colours in the alphabetical order of these names. The first variant of a
        surrogate in ``SURROGATE_COLORS`` has the colour from there.
    """
    chosen: dict[str, str] = {}
    ordered = sorted((label, component.name) for component, label in labels.items())
    for label, name in ordered:
        color = SURROGATE_COLORS.get(name)
        if color is not None and color not in chosen.values():
            chosen[label] = color
    every = (*_OTHER_COLORS, *SURROGATE_COLORS.values())
    free = [color for color in every if color not in chosen.values()]
    rest = [label for label, _ in ordered if label not in chosen]
    chosen |= dict(zip(rest, chain(free, cycle(every)), strict=False))
    return [chosen[label] for label, _ in ordered]
