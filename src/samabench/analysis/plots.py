"""Draws the results of runs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING, Any

import numpy as np

from samabench.analysis.results import (
    ProblemResults,
    SetupResult,
    collect_results,
)
from samabench.analysis.runs import FoundRuns
from samabench.analysis.setups import PARTS
from samabench.analysis.style import Look, choose_looks
from samabench.errors import ComparisonError, IssueCode, OutputError, SAMAbenchError

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.legend import Legend

VALUE_SCALES = ("auto", "linear", "log")
EVALUATION_SCALES = ("linear", "log")
# All lengths are in inches. A page is the text on an A4 page with margins of 2.5 cm, without
# two lines for a caption.
_PAGE = (6.3, 8.8)
# The room around the plots is always the same, so that all plots have the same size.
_ABOVE = 0.45  # a title of up to two lines
_BELOW = 0.6  # the numbers and the name of the horizontal axis
_LEFT = 1.1  # the same for the vertical axis
_RIGHT = 0.4  # the numbers of the lines
_LEGEND = 2.4  # a legend of up to 12 lines
_BETWEEN = 0.7  # from one plot to the next one below it
_BESIDE = 0.5  # from one plot to the next one on the right
_LEAST = 1.0  # the height of a plot, even if the page gets higher
_FONT_SIZE = 10
# With more setups than this, a page has a legend with smaller text.
_MANY = 12
_GREY = "#8c8c8c"
_SETTINGS = {
    "font.size": _FONT_SIZE,
    "axes.titlesize": 11,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": _GREY,
    "axes.linewidth": 0.8,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "lines.linewidth": 2,
    "lines.markersize": 7,
    "legend.frameon": False,
    # Text stays text. Some publishers refuse the default, which is type 3.
    "pdf.fonttype": 42,
}


def plot(
    found: FoundRuns,
    kind: str,
    output: str | Path,
    *,
    split: str | Sequence[str] = (),
    plots_per_page: int = 1,
    landscape: bool = False,
    value_scale: str = "auto",
    evaluation_scale: str = "linear",
    first_evaluation: int = 1,
    bands: bool = False,
) -> tuple[str, ...]:
    """Draw the results of setups into a PDF, with at least one page for each problem.

    A page has the size of the text on an A4 page. It is only higher if the names of the
    setups need more room. All plots in the PDF have the same size.

    Args:
        found: The runs to draw, from ``read_runs`` or ``filter_runs``.
        kind: ``curves`` for the best objective value after each evaluation.
        output: The file, whose name ends in ``.pdf``. An existing one is replaced.
        split: Parts of the setup, such as ``strategy``. Each of their values, or each
            combination, gets a plot of its own. By default, all setups are in one plot.
        plots_per_page: How many of these plots are on a page at most. Plots on the same page
            have the same axis with the objective values.
        landscape: Whether the pages are turned, so that they are wider than high.
        value_scale: The axis with the objective values: ``linear``, ``log`` for a
            logarithmic one, or ``auto``, which chooses ``log`` if all values are above 0
            and the largest is at least 100 times the smallest.
        evaluation_scale: The axis with the evaluations: ``linear`` or ``log``.
        first_evaluation: Where the curves start. A higher number shows only the end, and
            the axis with the objective values fits to it.
        bands: Whether to shade the middle half of the runs around each line.

    Returns:
        What to know about the plots, such as the runs that were left out.

    Raises:
        ComparisonError: If there is no such kind, part or scale, an option does not fit
            to the others, the runs end before the first evaluation, a logarithmic axis
            cannot show the values, the file has another ending, or none of the runs can
            be used.
        OutputError: If the file cannot be written.
        SAMAbenchError: If matplotlib is not installed.
    """
    split = (split,) if isinstance(split, str) else tuple(split)
    for value, known, what in (
        (kind, KINDS, "kind of plot"),
        *((part, PARTS, "part") for part in split),
        (value_scale, VALUE_SCALES, "scale"),
        (evaluation_scale, EVALUATION_SCALES, "scale"),
    ):
        if value not in known:
            raise ComparisonError(
                f"unknown {what} {value!r}; possible are: {', '.join(known)}"
            )
    if plots_per_page < 1:
        raise ComparisonError(f"a page has at least 1 plot, not {plots_per_page}")
    if plots_per_page > 1 and not split:
        raise ComparisonError(
            "a page can only have several plots if they are split by a part of the setup"
        )
    output = Path(output)
    if output.suffix.lower() != ".pdf":
        raise ComparisonError(
            f"the name of a plot has to end in .pdf, not {output.name}"
        )
    try:
        from matplotlib import style
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError as exc:
        raise SAMAbenchError(
            IssueCode.MISSING_OPTIONAL_DEPENDENCY,
            f"plots need matplotlib, which cannot be imported: {exc}. Install it with "
            "'uv sync --extra surrogates --extra plots', and name all other extras that "
            "you use, because uv removes the rest",
        ) from exc
    # The settings of the user do not count, so a plot looks the same on every computer.
    with style.context(["default", _SETTINGS]):
        figures, notes = draw_pages(
            found,
            kind,
            split=split,
            plots_per_page=plots_per_page,
            landscape=landscape,
            value_scale=value_scale,
            evaluation_scale=evaluation_scale,
            first_evaluation=first_evaluation,
            bands=bands,
        )
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            # Without a date, the same results always give the same file.
            with PdfPages(output, metadata={"CreationDate": None}) as pdf:
                for figure in figures:
                    pdf.savefig(figure)
        except OSError as exc:
            raise OutputError(
                IssueCode.OUTPUT_ERROR, f"cannot write {output}: {exc}"
            ) from exc
    return notes


@dataclass(frozen=True, slots=True)
class _Plot:
    """The setups in one plot.

    Args:
        title: What stands above it.
        names: The name of each setup, the best setup first.
        results: What each setup reached, in the same order.
        looks: What each setup looks like, in the same order.
    """

    title: str
    names: list[str]
    results: list[SetupResult]
    looks: list[Look]


@dataclass(frozen=True, slots=True)
class _Page:
    """The plots of one page, which are about the same problem.

    Args:
        one: The results on the problem.
        plots: The setups in each plot.
        places: How many plots the page has room for. Some places can stay empty.
        landscape: Whether the page is wider than high.
        value_scale: One of ``VALUE_SCALES``.
        evaluation_scale: One of ``EVALUATION_SCALES``.
        first_evaluation: Where curves start.
        bands: Whether curves shade the middle half of the runs.
    """

    one: ProblemResults
    plots: list[_Plot]
    places: int
    landscape: bool = False
    value_scale: str = "auto"
    evaluation_scale: str = "linear"
    first_evaluation: int = 1
    bands: bool = False

    def numbers(self) -> dict[str, int]:
        """Give every setup on the page a number, the best one of the first plot first."""
        names = dict.fromkeys(name for plot in self.plots for name in plot.names)
        return {name: number for number, name in enumerate(names, start=1)}


def draw_pages(
    found: FoundRuns,
    kind: str,
    *,
    split: Sequence[str] = (),
    plots_per_page: int = 1,
    **options: Any,
) -> tuple[list[Figure], tuple[str, ...]]:
    """Draw all pages.

    Args:
        found: The runs.
        kind: One of ``KINDS``.
        split: The parts whose values get plots of their own.
        plots_per_page: The largest number of plots on a page.
        **options: The other fields of ``_Page``.

    Returns:
        The pages, and what to know about them.
    """
    results = collect_results(found)
    shown = [part for part in results.parts if part not in split]
    looks = choose_looks({run.setup for run in found.runs}, shown)
    contents: list[tuple[ProblemResults, list[_Plot]]] = []
    notes = []
    for one in results.problems:
        groups = _split(one.setups, split)
        for start in range(0, len(groups), plots_per_page):
            on_page = groups[start : start + plots_per_page]
            plots = []
            for value, group in on_page:
                names = [", ".join(r.names[part] for part in shown) for r in group]
                plots.append(
                    _Plot(
                        ", ".join(filter(None, (one.problem, value))),
                        [name or value for name in names],
                        group,
                        [looks[r.setup] for r in group],
                    )
                )
            contents.append((one, plots))
        notes += [f"{one.problem}: {note}" for note in one.notes]
    every = [plot for _, plots in contents for plot in plots]
    if any(len(set(p.looks)) < len(p.looks) for p in every):
        notes.append(
            "Some lines in the same plot look the same, because a part of the setups has "
            "more values than there are looks for it. The numbers at their ends still tell "
            "them apart. --where and --split show fewer setups at once."
        )
    places = max(len(plots) for _, plots in contents)
    figures = [
        _KINDS[kind](_Page(one, plots, places, **options)) for one, plots in contents
    ]
    return figures, (*notes, *results.notes)


def _split(
    setups: Iterable[SetupResult], parts: Sequence[str]
) -> list[tuple[str, list[SetupResult]]]:
    """Divide setups by the values of some parts.

    Args:
        setups: The setups.
        parts: The parts. Those that are the same in all setups do not count.

    Returns:
        The name of each combination of values and its setups, in alphabetical order.
        Without parts, all setups are in one group without a name.
    """
    groups: dict[str, list[SetupResult]] = defaultdict(list)
    for result in setups:
        values = [result.names[part] for part in parts if part in result.names]
        groups[", ".join(values)].append(result)
    return sorted(groups.items())


def _draw_curves(page: _Page) -> Figure:
    """Draw the best objective value after each evaluation.

    Args:
        page: What to draw.

    Raises:
        ComparisonError: If the runs end before the first evaluation to show.
    """
    one = page.one
    first, last = page.first_evaluation, one.budget
    if not 1 <= first <= last:
        raise ComparisonError(
            f"the plot of {one.problem} can start at an evaluation from 1 to {last}, not "
            f"at {first}"
        )
    figure, all_axes, columns = _new_page(page)
    evaluations = np.arange(first, last + 1)
    # Small plots have fewer markers.
    markers = 5 if columns == 1 else 3
    for axes, in_plot in zip(all_axes, page.plots, strict=True):
        axes.set_xscale(page.evaluation_scale)
        axes.set_xlim(first, max(first + 1, last))
        for place, (result, look) in enumerate(
            zip(in_plot.results, in_plot.looks, strict=True)
        ):
            # Each line has its markers at other places, evenly spread along the axis.
            shares = np.arange(markers) + (place + 0.5) / len(in_plot.names)
            shares /= markers
            if page.evaluation_scale == "log":
                marked = first * (last / first) ** shares - first
            else:
                marked = len(evaluations) * shares
            shown = np.array(result.curves)[:, first - 1 :]
            low, middle, high = np.quantile(shown, (0.25, 0.5, 0.75), axis=0)
            axes.plot(
                evaluations,
                middle,
                drawstyle="steps-post",
                label=in_plot.names[place],
                markevery=np.unique(marked.astype(int)).tolist(),
                **_line(look),
            )
            if page.bands:
                axes.fill_between(
                    evaluations,
                    low,
                    high,
                    step="post",
                    color=look.color,
                    alpha=0.15,
                    linewidth=0,
                )
    for axes in all_axes[-columns:]:
        axes.set_xlabel("Evaluations")
    _name_values(figure, all_axes, f"Best objective value\n({_better(one)} is better)")
    _choose_scale(all_axes, page)
    for axes, in_plot in zip(all_axes, page.plots, strict=True):
        _number_lines(axes, in_plot, page.numbers())
    return figure


def _number_lines(axes: Axes, plot: _Plot, numbers: Mapping[str, int]) -> None:
    """Write the number of each setup to the right of a plot, connected to its line.

    Args:
        axes: The plot. Its scales, limits and height must be final.
        plot: The setups in it.
        numbers: The number of each name.
    """
    axes.set_ylim(axes.get_ylim())
    last = axes.get_xlim()[1]
    to_place = axes.transData + axes.transAxes.inverted()
    ends = to_place.transform([(last, result.median) for result in plot.results])[:, 1]
    order = np.argsort(ends, kind="stable")
    # Numbers stand next to the ends of their lines, but never on top of each other. If
    # there is not enough room for that, they are smaller.
    area = axes.get_window_extent()
    height = area.height / axes.figure.dpi * 72
    size = min(_FONT_SIZE, height / 1.1 / len(order))
    below = np.arange(len(order)) * size * 1.1 / height
    places = np.maximum.accumulate(ends[order] - below) + below
    places = np.minimum(places, 1 - below[::-1])
    for index, place in zip(order, places, strict=True):
        axes.annotate(
            str(numbers[plot.names[index]]),
            (1, ends[index]),
            xytext=(1 + 0.2 * axes.figure.dpi / area.width, place),
            xycoords="axes fraction",
            fontsize=size,
            va="center",
            arrowprops={"arrowstyle": "-", "color": _GREY, "lw": 0.6, "shrinkB": 0},
            annotation_clip=False,
        )


# How each kind of plot is drawn.
_KINDS = {"curves": _draw_curves}
KINDS = tuple(_KINDS)


def _new_page(
    page: _Page,
) -> tuple[Figure, list[Axes], int]:
    """Create a page with empty plots, which have the same size on every page.

    Args:
        page: What will be drawn.

    Returns:
        The page, its plots and the number of columns.
    """
    from matplotlib.figure import Figure

    width, height = _PAGE[::-1] if page.landscape else _PAGE
    if page.landscape:
        columns = min(page.places, 2) if page.places < 5 else 3
    else:
        columns = 1 if page.places < 4 else 2
    rows = -(-page.places // columns)
    around = _ABOVE + _BELOW + _BETWEEN * (rows - 1)
    high = max((height - around - _LEGEND) / rows, _LEAST)
    wide = (width - _LEFT - _RIGHT - _BESIDE * (columns - 1)) / columns
    figure = Figure(figsize=(width, height))
    names = _add_legend(figure, page)
    around += names.get_window_extent().height / figure.dpi
    height = max(height, around + high * rows)
    figure.set_figheight(height)
    all_axes: list[Axes] = []
    for index, in_plot in enumerate(page.plots):
        row, column = divmod(index, columns)
        bottom = height - _ABOVE - high - row * (high + _BETWEEN)
        start = _LEFT + column * (wide + _BESIDE)
        axes = figure.add_axes(
            (start / width, bottom / height, wide / width, high / height),
            sharex=all_axes[0] if all_axes else None,
            sharey=all_axes[0] if all_axes else None,
        )
        axes.tick_params(labelleft=column == 0)
        # About 11 letters are an inch wide.
        axes.set_title(_wrap(in_plot.title, int(11 * (wide + _RIGHT))), loc="left")
        all_axes.append(axes)
    names.set_bbox_to_anchor((0.1 / width, (bottom - _BELOW) / height))
    return figure, all_axes, columns


def _wrap(name: str, longest: int) -> str:
    """Divide a long name into lines.

    Args:
        name: The name of a plot.
        longest: How many letters a line can have.
    """
    return fill(name, longest, break_long_words=False, break_on_hyphens=False)


def _add_legend(figure: Figure, page: _Page) -> Legend:
    """Explain the numbers and looks of the setups.

    Args:
        figure: The page.
        page: What is on it.
    """
    from matplotlib.lines import Line2D

    looks = {
        name: look
        for plot in page.plots
        for name, look in zip(plot.names, plot.looks, strict=True)
    }
    numbers = page.numbers()
    for columns in (4, 3, 2, 1):
        legend = figure.legend(
            [Line2D([], [], **_line(looks[name])) for name in numbers],
            [f"{number}  {name}" for name, number in numbers.items()],
            loc="upper left",
            ncols=columns,
            title="Best setup first" if len(page.plots) == 1 else None,
            alignment="left",
            handlelength=4,
            fontsize=8 if len(numbers) > _MANY else _FONT_SIZE,
            borderaxespad=0,
        )
        if columns == 1 or legend.get_window_extent().width <= figure.bbox.width:
            break
        legend.remove()
    return legend


def _name_values(figure: Figure, all_axes: Sequence[Axes], text: str) -> None:
    """Name the vertical axis once for all plots on a page.

    Args:
        figure: The page.
        all_axes: The plots on it.
        text: The name.
    """
    middle = (all_axes[0].get_position().y1 + all_axes[-1].get_position().y0) / 2
    figure.text(
        0.05 / figure.get_figwidth(),
        middle,
        text,
        rotation="vertical",
        va="center",
        multialignment="center",
    )


def _choose_scale(all_axes: Sequence[Axes], page: _Page) -> None:
    """Set the scale of the axis with the objective values.

    Args:
        all_axes: The plots of a page, which share this axis.
        page: Says which scale it should have.

    Raises:
        ComparisonError: If it should be logarithmic, but some values are not above 0.
    """
    limits = [axes.dataLim.intervaly for axes in all_axes]
    lowest, highest = np.min(limits), np.max(limits)
    scale = page.value_scale
    if scale == "log" and lowest <= 0:
        raise ComparisonError(
            f"{page.one.problem} has values of 0 or below, which a logarithmic axis "
            "cannot show"
        )
    if scale == "auto":
        scale = "log" if lowest > 0 and highest >= 100 * lowest else "linear"
    all_axes[0].set_yscale(scale)


def _line(look: Look) -> dict[str, Any]:
    """Describe a line with markers for matplotlib.

    Args:
        look: What it looks like.
    """
    return {
        "color": look.color,
        "ls": look.line,
        "marker": look.marker,
        # An empty marker is white, so that its line does not shine through.
        "fillstyle": "full" if look.filling == "none" else look.filling,
        "markerfacecolor": "white" if look.filling == "none" else look.color,
        "markerfacecoloralt": "white",
    }


def _better(one: ProblemResults) -> str:
    """Say which objective values are better, ``lower`` or ``higher``.

    Args:
        one: The results on the problem.
    """
    return "higher" if one.maximized else "lower"
