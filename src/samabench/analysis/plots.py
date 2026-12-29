"""Draws the results of runs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from textwrap import fill
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from samabench.analysis.groups import (
    all_values,
    average_places,
    describe_groups,
    explain_no_group,
    find_groups,
)
from samabench.analysis.ranking import SetupRanking, rank_setups
from samabench.analysis.results import (
    ProblemResults,
    SetupResult,
    collect_results,
    time_notes,
)
from samabench.analysis.runs import FoundRuns
from samabench.analysis.setups import PARTS, Setup
from samabench.analysis.style import Look, choose_looks
from samabench.analysis.tables import number_text
from samabench.core.arrays import FloatVector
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
_NAMES = 3.2  # the names of setups on the left
_LEGEND = 2.4  # a legend of up to 12 lines
_BETWEEN = 0.7  # from one plot to the next one below it
_BESIDE = 0.5  # from one plot to the next one on the right
_LEAST = 1.0  # the height of a plot, even if the page gets higher
_LINE = 0.12  # the least height of a line of text beside a bar
_FONT_SIZE = 10
# With more setups than this, a page has smaller text and markers.
_MANY = 12
_GREY = "#8c8c8c"
# Two blues for the work of the surrogate, and another colour for the problem.
_TIMES = {"Fitting": "#0f4a96", "Predicting": "#6aabf1", "Evaluating": "#f5b84b"}
# The best and the worst place in a heat map. Numbers are white in this share of the colours
# from the best one on, because black is easier to read in all others.
_PLACES = ("#0f4a96", "#e8f1fb")
_WHITE_UNTIL = 0.3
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
    rows: str | None = None,
    columns: str | None = None,
    split: str | Sequence[str] = (),
    plots_per_page: int = 1,
    best: str | None = None,
    landscape: bool = False,
    horizontal: bool = False,
    value_scale: str = "auto",
    evaluation_scale: str = "linear",
    first_evaluation: int = 1,
    bands: bool = False,
) -> tuple[str, ...]:
    """Draw the results of setups into a PDF, with at least one page for each problem.

    A page has the size of the text on an A4 page. It is only higher if the names of the
    setups need more room. All plots in the PDF have the same size. A heat map is a single
    page for all problems, only as high as its rows need.

    Args:
        found: The runs to draw, from ``read_runs`` or ``filter_runs``.
        kind: ``curves`` for the best objective value after each evaluation, ``boxes`` for
            the final results, ``times`` for how long the runs worked, ``ranking`` for how
            well the surrogates ranked candidates, or ``heatmap`` for the average places of
            every combination of two parts. ``ranking`` has two pages where the others have
            one, and needs the values that ``calculate_fitness`` saves.
        output: The file, whose name ends in ``.pdf``. An existing one is replaced.
        rows: The part of the setup whose values are the rows of a ``heatmap``.
        columns: The part whose values are its columns. Except for these two parts and
            ``landscape``, a heat map has no options.
        split: Parts of the setup, such as ``strategy``. Each of their values, or each
            combination, gets a plot of its own. By default, all setups are in one plot.
        plots_per_page: How many of these plots are on a page at most. Plots on the same page
            have the same axis with the objective values.
        best: A part of the setup, such as ``surrogate``. For each of its values, a plot
            shows only the setup with the best median.
        landscape: Whether the pages are turned, so that they are wider than high.
        horizontal: Whether ``boxes`` lie, with their names over them. By default, they stand
            upright and have numbers, which a legend explains.
        value_scale: The axis with the objective values: ``linear``, ``log`` for a
            logarithmic one, or ``auto``, which chooses ``log`` if all values are above 0
            and the largest is at least 100 times the smallest. ``times`` and ``ranking``
            are always linear.
        evaluation_scale: The axis with the evaluations in ``curves``: ``linear`` or
            ``log``.
        first_evaluation: Where ``curves`` start. A higher number shows only the end, and
            the axis with the objective values fits to it.
        bands: Whether ``curves`` shade the middle half of the runs around each line.

    Returns:
        What to know about the plots, such as the runs that were left out.

    Raises:
        ComparisonError: If there is no such kind, part or scale, an option does not fit
            to the others, a heat map finds no setups to compare, the runs end before the
            first evaluation, a logarithmic axis cannot show the values, the file has
            another ending, or none of the runs can be used.
        OutputError: If the file cannot be written.
        SAMAbenchError: If matplotlib is not installed.
    """
    split = (split,) if isinstance(split, str) else tuple(split)
    for value, known, what in (
        (kind, KINDS, "kind of plot"),
        *((part, PARTS, "part") for part in split),
        *((part, (None, *PARTS), "part") for part in (best, rows, columns)),
        (value_scale, VALUE_SCALES, "scale"),
        (evaluation_scale, EVALUATION_SCALES, "scale"),
    ):
        if value not in known:
            raise ComparisonError(
                f"unknown {what} {value!r}; possible are: {', '.join(filter(None, known))}"
            )
    if kind != "heatmap" and (rows is not None or columns is not None):
        raise ComparisonError(f"only a heatmap has rows and columns, not {kind}")
    if kind == "heatmap":
        if rows is None or columns is None or rows == columns:
            raise ComparisonError(
                "a heatmap needs one part of the setup for its rows and another one for its "
                "columns"
            )
        if split or best is not None or value_scale != "auto":
            raise ComparisonError(
                "a heatmap shows the places of all setups in one plot, so it cannot be "
                "split, show only the best ones or have a scale for values"
            )
    if plots_per_page < 1:
        raise ComparisonError(f"a page has at least 1 plot, not {plots_per_page}")
    if plots_per_page > 1 and not split:
        raise ComparisonError(
            "a page can only have several plots if they are split by a part of the setup"
        )
    if horizontal and kind != "boxes":
        raise ComparisonError(f"only boxes can be horizontal, not {kind}")
    if kind != "curves" and (
        bands or evaluation_scale == "log" or first_evaluation != 1
    ):
        raise ComparisonError(
            f"only curves have bands and an axis with evaluations, not {kind}"
        )
    if kind in ("times", "ranking") and value_scale == "log":
        raise ComparisonError(f"{kind} has no logarithmic axis")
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
        if rows is not None and columns is not None:
            figures, notes = draw_heatmap(found, rows, columns, landscape=landscape)
        else:
            figures, notes = draw_pages(
                found,
                kind,
                split=split,
                plots_per_page=plots_per_page,
                best=best,
                landscape=landscape,
                horizontal=horizontal,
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
        most: The largest number of setups in a plot, on any page.
        lines: The largest number of lines that the names of the setups in a plot need, on
            any page.
        landscape: Whether the page is wider than high.
        horizontal: Whether boxes lie.
        value_scale: One of ``VALUE_SCALES``.
        evaluation_scale: One of ``EVALUATION_SCALES``.
        first_evaluation: Where curves start.
        bands: Whether curves shade the middle half of the runs.
        rankings: How well the surrogate of each setup ranked candidates. Only the kind
            ``ranking`` needs it.
    """

    one: ProblemResults
    plots: list[_Plot]
    places: int
    most: int
    lines: int
    landscape: bool = False
    horizontal: bool = False
    value_scale: str = "auto"
    evaluation_scale: str = "linear"
    first_evaluation: int = 1
    bands: bool = False
    rankings: Mapping[Setup, SetupRanking] = field(default_factory=dict)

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
    best: str | None = None,
    **options: Any,
) -> tuple[list[Figure], tuple[str, ...]]:
    """Draw all pages.

    Args:
        found: The runs.
        kind: One of ``KINDS``, but not ``heatmap``.
        split: The parts whose values get plots of their own.
        plots_per_page: The largest number of plots on a page.
        best: The part for whose values only the best setup is shown, or ``None``.
        **options: The other fields of ``_Page``.

    Returns:
        The pages, and what to know about them.

    Raises:
        ComparisonError: If there is nothing to draw, or an option does not fit to the runs.
    """
    results = collect_results(found)
    shown = [part for part in results.parts if part not in split]
    looks = choose_looks({run.setup for run in found.runs}, shown)
    contents: list[tuple[ProblemResults, list[_Plot], dict[Setup, SetupRanking]]] = []
    notes = []
    for one in results.problems:
        about = [*one.notes, *(time_notes(one) if kind == "times" else ())]
        rankings, setups = {}, one.setups
        if kind == "ranking":
            ranked, about_ranking = rank_setups(one)
            about += about_ranking
            rankings = {ranking.result.setup: ranking for ranking in ranked}
            setups = tuple(ranking.result for ranking in ranked)
        notes += [f"{one.problem}: {note}" for note in about]
        groups = _split(setups, split)
        if best is not None:
            groups = [(value, _keep_best(group, best)) for value, group in groups]
        for start in range(0, len(groups), plots_per_page):
            on_page = groups[start : start + plots_per_page]
            styles = {looks[r.setup].line for _, group in on_page for r in group}
            plots = []
            for value, group in on_page:
                names = [", ".join(r.names[part] for part in shown) for r in group]
                plots.append(
                    _Plot(
                        ", ".join(filter(None, (one.problem, value))),
                        [name or value for name in names],
                        group,
                        [
                            # A style that all lines have tells nothing, and solid lines
                            # are the easiest to follow.
                            replace(looks[r.setup], line="solid")
                            if len(styles) == 1
                            else looks[r.setup]
                            for r in group
                        ],
                    )
                )
            contents.append((one, plots, rankings))
    if not contents:
        raise ComparisonError("\n".join(["there is nothing to draw", *notes]))
    if best is not None:
        notes.append(
            f"For each value of {best}, a plot shows only the setup with the best median. "
            "It was chosen by the same results that the plot shows, so it looks a little "
            "better than it is."
        )
    every = [plot for _, plots, _ in contents for plot in plots]
    if kind == "curves" and any(len(set(p.looks)) < len(p.looks) for p in every):
        notes.append(
            "Some lines in the same plot look the same, because a part of the setups has "
            "more values than there are looks for it. The numbers at their ends still tell "
            "them apart. --where, --split and --best show fewer setups at once."
        )
    places = max(len(plots) for _, plots, _ in contents)
    most = max(len(plot.names) for plot in every)
    lines = max(
        len(plot.names) * max(_wrap(name).count("\n") + 1 for name in plot.names)
        for plot in every
    )
    figures = []
    for one, plots, rankings in contents:
        page = _Page(one, plots, places, most, lines, rankings=rankings, **options)
        figures += _KINDS[kind](page)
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


def _keep_best(setups: Sequence[SetupResult], part: str) -> list[SetupResult]:
    """Keep only the best setup for each value of a part.

    Args:
        setups: The setups, the best one first.
        part: The part.
    """
    first = {getattr(result.setup, part): result for result in reversed(setups)}
    return [result for result in setups if result in first.values()]


def _draw_curves(page: _Page) -> list[Figure]:
    """Draw the best objective value after each evaluation.

    Args:
        page: What to draw.

    Returns:
        One page.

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
    figure, all_axes, columns = _new_page(
        page, legend="lines", sharex=True, sharey=True
    )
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
    _choose_scale(all_axes, "y", page)
    for axes, in_plot in zip(all_axes, page.plots, strict=True):
        ends = [result.median for result in in_plot.results]
        _number_lines(axes, in_plot, page.numbers(), ends)
    return [figure]


def _draw_ranking(page: _Page) -> list[Figure]:
    """Draw how well the surrogates ranked candidates during the run.

    Args:
        page: What to draw.

    Returns:
        A page with Kendall's tau, and one with the share of the best candidates that were
        evaluated. A page without any line is left out.
    """
    order = (
        "Kendall's tau between prediction and\nfitness (1: same order, 0: no relation)"
    )
    choice = "Share of the best candidates that\nwere evaluated (higher is better)"
    figures = [
        _draw_shares(page, SetupRanking.tau_curve, order),
        _draw_shares(page, SetupRanking.found_curve, choice, at_random=True),
    ]
    return [figure for figure in figures if figure is not None]


def _draw_shares(
    page: _Page,
    curve: Callable[[SetupRanking, int], tuple[FloatVector, FloatVector]],
    name: str,
    at_random: bool = False,
) -> Figure | None:
    """Draw one of the two numbers about the ranking.

    Args:
        page: What to draw.
        curve: Calculates the line of a setup.
        name: What stands beside the vertical axis.
        at_random: Whether a dotted line shows what a random choice would reach.

    Returns:
        The page, or ``None`` if no setup has a line.
    """
    budget = page.one.budget
    curves = {setup: curve(one, budget) for setup, one in page.rankings.items()}
    plots = []
    for in_plot in page.plots:
        rows = zip(in_plot.names, in_plot.results, in_plot.looks, strict=True)
        # Strategies that do not choose have no line for their choice.
        kept = [row for row in rows if len(curves[row[1].setup][0])]
        if kept:
            names, results, looks = map(list, zip(*kept, strict=True))
            plots.append(replace(in_plot, names=names, results=results, looks=looks))
    if not plots:
        return None
    page = replace(page, plots=plots)
    figure, all_axes, columns = _new_page(
        page, legend="lines", sharex=True, sharey=True
    )
    for axes, in_plot in zip(all_axes, plots, strict=True):
        axes.set_xlim(0, budget)
        axes.axhline(0, color=_GREY, lw=0.8)
        rows = zip(in_plot.names, in_plot.results, in_plot.looks, strict=True)
        for setup_name, result, look in rows:
            axes.plot(*curves[result.setup], label=setup_name, **_line(look))
            if at_random:
                _, evaluated, expected = page.rankings[result.setup].choice()
                axes.axhline(expected / evaluated, color=_GREY, ls=":", lw=1.5)
    for axes in all_axes[-columns:]:
        axes.set_xlabel("Evaluations")
    _name_values(figure, all_axes, name)
    for axes, in_plot in zip(all_axes, plots, strict=True):
        ends = [float(curves[result.setup][1][-1]) for result in in_plot.results]
        _number_lines(axes, in_plot, page.numbers(), ends)
    return figure


def _number_lines(
    axes: Axes, plot: _Plot, numbers: Mapping[str, int], values: Sequence[float]
) -> None:
    """Write the number of each setup to the right of a plot, connected to its line.

    Args:
        axes: The plot. Its scales, limits and height must be final.
        plot: The setups in it.
        numbers: The number of each name.
        values: Where the line of each setup ends.
    """
    axes.set_ylim(axes.get_ylim())
    last = axes.get_xlim()[1]
    to_place = axes.transData + axes.transAxes.inverted()
    ends = to_place.transform([(last, value) for value in values])[:, 1]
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


def _draw_boxes(page: _Page) -> list[Figure]:
    """Draw the final results, with a box for each setup and a dot for each run.

    Args:
        page: What to draw.

    Returns:
        One page.
    """
    upright = not page.horizontal
    many = page.most * page.places > _MANY
    if upright:
        figure, all_axes, columns = _new_page(page, legend="markers", sharey=True)
    else:
        left = _NAMES if many else 0.2
        figure, all_axes, columns = _new_page(page, left=left, sharex=True)
    numbers = page.numbers()
    for axes, in_plot in zip(all_axes, page.plots, strict=True):
        for place, (result, look) in enumerate(
            zip(in_plot.results, in_plot.looks, strict=True)
        ):
            axes.boxplot(
                [result.final],
                orientation="vertical" if upright else "horizontal",
                positions=[place],
                widths=0.6 if upright or many else 0.45,
                whis=(0, 100),
                showfliers=False,
                patch_artist=True,
                manage_ticks=False,
                boxprops={
                    "facecolor": f"{look.color}40",
                    "edgecolor": _GREY,
                    "lw": 0.8,
                },
                medianprops={"color": "black", "lw": 2},
                whiskerprops={"color": _GREY, "lw": 0.8},
                capprops={"color": _GREY, "lw": 0.8},
            )
            # Equal results are not on top of each other.
            runs = len(result.final)
            across = place + (np.arange(runs) - (runs - 1) / 2) * 0.35 / runs
            axes.plot(
                *((across, result.final) if upright else (result.final, across)),
                **_line(look) | {"ls": "none", "ms": 4 if many else 6},
            )
        places = range(len(in_plot.names))
        if upright:
            axes.set_xticks(places, [str(numbers[name]) for name in in_plot.names])
            # Smaller numbers if there is no room for two digits below each box.
            room = axes.get_window_extent().width / figure.dpi * 72 / page.most
            axes.tick_params(axis="x", length=0, labelsize=min(_FONT_SIZE, room / 1.5))
            axes.grid(visible=False, axis="x")
        elif many:
            _list_names(axes, in_plot, page.lines)
        else:
            _list_names(axes, in_plot, page.lines, over=True)
    one = page.one
    text = f"after {one.budget} evaluations"
    better = f"({_better(one)} is better)"
    if upright:
        _name_values(figure, all_axes, f"Best objective value\n{text}\n{better}")
    else:
        all_axes[-1].set_xlabel(f"Best objective value {text}\n{better}")
    _choose_scale(all_axes, "y" if upright else "x", page)
    return [figure]


def _draw_times(page: _Page) -> list[Figure]:
    """Draw how long the runs worked for one evaluation.

    Args:
        page: What to draw.

    Returns:
        One page.
    """
    figure, all_axes, _ = _new_page(page, left=_NAMES, top=0.3, sharex=True)
    text = "Milliseconds per evaluation"
    for axes, in_plot in zip(all_axes, page.plots, strict=True):
        _list_names(axes, in_plot, page.lines)
        places = range(len(in_plot.names))
        times = [result.milliseconds() for result in in_plot.results]
        ends = np.zeros(len(times))
        for column, (name, color) in enumerate(_TIMES.items()):
            widths = np.array([time[column] or 0.0 for time in times])
            axes.barh(places, widths, 0.6, ends, color=color, label=name)
            ends += widths
        for place, end, (*_, evaluating) in zip(places, ends, times, strict=True):
            star = ""
            if evaluating is None:
                star = " *"
                text = "Milliseconds per evaluation\n(* without evaluating: not saved)"
            axes.text(
                end,
                place,
                f" {number_text(end, 3)}{star}",
                va="center",
                fontsize=axes.get_yticklabels()[0].get_fontsize(),
            )
        # Room for the numbers.
        axes.margins(x=0.15)
    all_axes[-1].set_xlabel(text)
    bars, _ = all_axes[0].get_legend_handles_labels()
    figure.legend(handles=bars, loc="upper left", ncols=len(_TIMES))
    return [figure]


# How each kind of plot that has pages for every problem is drawn.
_KINDS = {
    "curves": _draw_curves,
    "boxes": _draw_boxes,
    "times": _draw_times,
    "ranking": _draw_ranking,
}
KINDS = (*_KINDS, "heatmap")


def draw_heatmap(
    found: FoundRuns, rows: str, columns: str, *, landscape: bool = False
) -> tuple[list[Figure], tuple[str, ...]]:
    """Draw the average place of every combination of two parts, over all problems.

    Args:
        found: The runs.
        rows: The part whose values are the rows.
        columns: The part whose values are the columns.
        landscape: Whether the page is as wide as an A4 page is high.

    Returns:
        A list with the page, and what to know about it.

    Raises:
        ComparisonError: If no group of setups has all combinations.
    """
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    results = collect_results(found)
    groups, notes = find_groups(results, [rows, columns])
    combinations = all_values(groups)
    places, used = average_places(groups, combinations)
    if not used:
        raise ComparisonError(
            f"a heatmap needs setups with all combinations of {rows} and {columns} that are "
            f"equal in everything else. {explain_no_group(groups, combinations)}"
        )
    # The combinations are sorted by their places, so the best row and column come first.
    in_rows = list(dict.fromkeys(row for row, _ in places))
    in_columns = list(dict.fromkeys(column for _, column in places))

    letter = 0.08  # the width of a letter
    width = _PAGE[landscape]
    room = width - letter * max(map(len, in_rows)) - 0.6
    longest = letter * max(map(len, in_columns))
    turned = longest > room / len(in_columns)
    height = 1.8 + 0.45 * len(in_rows) + (longest if turned else 0)
    figure = Figure(figsize=(width, height), layout="constrained")
    axes = figure.add_subplot()
    grid = np.full((len(in_rows), len(in_columns)), np.nan)
    for (row, column), place in places.items():
        cell = in_rows.index(row), in_columns.index(column)
        grid[cell] = place
        share = (place - 1) / (len(places) - 1)
        axes.text(
            cell[1] + 0.5,
            cell[0] + 0.5,
            f"{place:.1f}",
            ha="center",
            va="center",
            color="white" if share <= _WHITE_UNTIL else "black",
        )
    axes.pcolormesh(
        grid,
        cmap=LinearSegmentedColormap.from_list("places", _PLACES),
        vmin=1,
        vmax=len(places),
        edgecolors="white",
        linewidth=2,
    )
    axes.set_ylim(len(in_rows), 0)
    axes.set_yticks(np.arange(len(in_rows)) + 0.5, in_rows)
    axes.xaxis.tick_top()
    axes.xaxis.set_label_position("top")
    axes.set_xticks(
        np.arange(len(in_columns)) + 0.5,
        in_columns,
        rotation="vertical" if turned else "horizontal",
    )
    axes.set_xlabel(columns, weight="bold", labelpad=8)
    axes.set_ylabel(rows, weight="bold", labelpad=8)
    axes.tick_params(length=0)
    axes.grid(visible=False)
    axes.spines[:].set_visible(False)
    empty = " Empty: no runs to compare." if np.isnan(grid).any() else ""
    text = (
        f"Average places of {len(places)} combinations, from 1 (always the best) to "
        f"{len(places)} (always the worst), in {describe_groups(used, groups)}.{empty}"
    )
    figure.supxlabel(_wrap(text, int(width / letter)), x=0.01, ha="left", fontsize=9)
    on_problems = [f"{o.problem}: {note}" for o in results.problems for note in o.notes]
    return [figure], (*notes, *on_problems, *results.notes)


def _new_page(
    page: _Page,
    *,
    left: float = _LEFT,
    top: float = 0,
    legend: str = "",
    sharex: bool = False,
    sharey: bool = False,
) -> tuple[Figure, list[Axes], int]:
    """Create a page with empty plots, which have the same size on every page.

    Args:
        page: What will be drawn.
        left: The room to the left of the plots.
        top: More room above the first plot.
        legend: What the legend below the plots shows, ``lines`` or ``markers``. Without it,
            there is no legend, and the names of the setups need room beside the plots.
        sharex: Whether all plots have the same horizontal axis.
        sharey: Whether all plots have the same vertical axis.

    Returns:
        The page, its plots and the number of columns.
    """
    from matplotlib.figure import Figure

    width, height = _PAGE[::-1] if page.landscape else _PAGE
    if not legend:
        columns = 1
    elif page.landscape:
        columns = min(page.places, 2) if page.places < 5 else 3
    else:
        columns = 1 if page.places < 4 else 2
    rows = -(-page.places // columns)
    around = top + _ABOVE + _BELOW + _BETWEEN * (rows - 1)
    room = height - around - (_LEGEND if legend else 0)
    high = max(room / rows, _LEAST if legend else _LINE * page.lines)
    wide = (width - left - _RIGHT - _BESIDE * (columns - 1)) / columns
    figure = Figure(figsize=(width, height))
    names = _add_legend(figure, page, legend == "lines") if legend else None
    if names is not None:
        around += names.get_window_extent().height / figure.dpi
    height = max(height, around + high * rows)
    figure.set_figheight(height)
    all_axes: list[Axes] = []
    for index, in_plot in enumerate(page.plots):
        row, column = divmod(index, columns)
        bottom = height - top - _ABOVE - high - row * (high + _BETWEEN)
        start = left + column * (wide + _BESIDE)
        axes = figure.add_axes(
            (start / width, bottom / height, wide / width, high / height),
            sharex=all_axes[0] if sharex and all_axes else None,
            sharey=all_axes[0] if sharey and all_axes else None,
        )
        axes.tick_params(labelleft=not sharey or column == 0)
        # About 11 letters are an inch wide.
        axes.set_title(_wrap(in_plot.title, int(11 * (wide + _RIGHT))), loc="left")
        all_axes.append(axes)
    if names is not None:
        names.set_bbox_to_anchor((0.1 / width, (bottom - _BELOW) / height))
    return figure, all_axes, columns


def _wrap(name: str, longest: int = 42) -> str:
    """Divide a long name into lines.

    Args:
        name: The name of a setup or a plot.
        longest: How many letters a line can have.
    """
    return fill(name, longest, break_long_words=False, break_on_hyphens=False)


def _list_names(axes: Axes, plot: _Plot, lines: int, over: bool = False) -> None:
    """Write the names of the setups to the left of a plot, the best one at the top.

    Args:
        axes: The plot.
        plot: The setups in it.
        lines: How many lines of text need room beside the plot.
        over: Whether the names stand in the plot instead, over each setup.
    """
    places = range(len(plot.names))
    axes.set_yticks(places, [] if over else [_wrap(name) for name in plot.names])
    axes.set_ylim(len(plot.names) - 0.5, -0.75 if over else -0.5)
    room = axes.get_window_extent().height / axes.figure.dpi * 72 / lines
    axes.tick_params(axis="y", length=0, labelsize=min(_FONT_SIZE, room / 1.2))
    axes.grid(visible=False, axis="y")
    if over:
        for place, name in zip(places, plot.names, strict=True):
            axes.annotate(
                name,
                (0, place - 0.27),
                xytext=(4, 0),
                xycoords=("axes fraction", "data"),
                textcoords="offset points",
                va="bottom",
            )


def _add_legend(figure: Figure, page: _Page, lines: bool) -> Legend:
    """Explain the numbers and looks of the setups.

    Args:
        figure: The page.
        page: What is on it.
        lines: Whether the setups are lines and not only markers.
    """
    from matplotlib.lines import Line2D

    looks = {
        name: look
        for plot in page.plots
        for name, look in zip(plot.names, plot.looks, strict=True)
    }
    style = {} if lines else {"ls": "none"}
    numbers = page.numbers()
    for columns in (4, 3, 2, 1):
        legend = figure.legend(
            [Line2D([], [], **_line(looks[name]) | style) for name in numbers],
            [f"{number}  {name}" for name, number in numbers.items()],
            loc="upper left",
            ncols=columns,
            title="Best setup first" if len(page.plots) == 1 else None,
            alignment="left",
            handlelength=4 if lines else 1,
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


def _choose_scale(
    all_axes: Sequence[Axes], axis: Literal["x", "y"], page: _Page
) -> None:
    """Set the scale of the axis with the objective values.

    Args:
        all_axes: The plots of a page, which share this axis.
        axis: Which one it is.
        page: Says which scale it should have.

    Raises:
        ComparisonError: If it should be logarithmic, but some values are not above 0.
    """
    limits = [getattr(axes.dataLim, f"interval{axis}") for axes in all_axes]
    lowest, highest = np.min(limits), np.max(limits)
    scale = page.value_scale
    if scale == "log" and lowest <= 0:
        raise ComparisonError(
            f"{page.one.problem} has values of 0 or below, which a logarithmic axis "
            "cannot show"
        )
    if scale == "auto":
        scale = "log" if lowest > 0 and highest >= 100 * lowest else "linear"
    all_axes[0].set(**{f"{axis}scale": scale})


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
