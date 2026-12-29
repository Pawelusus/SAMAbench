import json
import sys
from pathlib import Path
from typing import Any

import pytest

from samabench.analysis import plot, read_runs
from samabench.analysis.plots import draw_heatmap, draw_pages
from samabench.errors import ComparisonError, IssueCode, OutputError, SAMAbenchError
from tests.helpers import named, write_ranked_run, write_run


def draw(folder: Path, kind: str, **options: Any) -> list[Any]:
    """Draw the runs in a folder and return the plots of all pages."""
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    pages, _ = draw_pages(read_runs(folder), kind, **options)
    return [axes for page in pages for axes in page.axes]


def lines(axes: Any) -> dict[str, list[float]]:
    """Return the values of the lines that stand for setups, by their names."""
    return {
        line.get_label(): list(line.get_ydata())
        for line in axes.lines
        if not line.get_label().startswith("_")
    }


def legend(axes: Any) -> list[str]:
    """Return the names in the legend of the page."""
    return [text.get_text() for text in axes.figure.legends[0].get_texts()]


def inches(axes: Any) -> tuple[float, float]:
    """Return the width and the height of a plot."""
    size = axes.get_window_extent().size / axes.figure.dpi
    return round(size[0], 6), round(size[1], 6)


def write_setups(folder: Path, **setups: list[list[float]]) -> None:
    """Write one run for each list of objective values, by the name of the surrogate."""
    for name, runs in setups.items():
        for seed, objectives in enumerate(runs, start=1):
            write_run(
                folder / name / str(seed), objectives, seed=seed, surrogate=named(name)
            )


def write_variants(folder: Path, values: dict[tuple[str, int], float]) -> None:
    """Write one run for each surrogate and size of its archive."""
    for (surrogate, size), value in values.items():
        write_run(
            folder / surrogate / str(size),
            [value],
            surrogate=named(surrogate),
            archive_management=named("best_measured", max_size=size),
        )


def test_curve_is_the_median_and_its_band_the_middle_half(tmp_path: Path) -> None:
    write_setups(tmp_path, rbf=[[4, 2, 9], [8, 6, 9]])
    assert not draw(tmp_path, "curves")[0].collections
    (axes,) = draw(tmp_path, "curves", bands=True)
    assert axes.get_title(loc="left") == "sphere"
    assert lines(axes) == {"rbf": [6, 4, 4]}
    (band,) = axes.collections
    assert band.get_datalim(axes.transData).intervaly == pytest.approx([3, 7])


def test_curve_goes_on_if_a_run_left_budget_unused(tmp_path: Path) -> None:
    write_setups(tmp_path, rbf=[[5, 4], [5, 3, 1]])
    file = tmp_path / "rbf" / "1" / "resolved-config.json"
    config = json.loads(file.read_text())
    config["experiment"]["evaluation_budget"] = 3
    file.write_text(json.dumps(config))
    (axes,) = draw(tmp_path, "curves")
    assert lines(axes) == {"rbf": [5, 3.5, 2.5]}


def test_curves_can_show_only_the_end(tmp_path: Path) -> None:
    write_setups(tmp_path, rbf=[[1000, 4, 3, 2]])
    (axes,) = draw(tmp_path, "curves", first_evaluation=3)
    assert lines(axes) == {"rbf": [3, 2]}
    assert axes.get_xlim() == (3, 4)
    # The axis fits to what is shown.
    assert axes.get_ylim()[1] < 4
    assert axes.get_yscale() == "linear"
    for wrong in (0, 5):
        with pytest.raises(ComparisonError, match=f"from 1 to 4, not at {wrong}"):
            draw(tmp_path, "curves", first_evaluation=wrong)


def test_numbers_at_the_lines_are_those_of_the_legend(tmp_path: Path) -> None:
    ends = {"a": 5.0, "b": 0.0, "c": 5.01, "d": 100.0, "e": 99.9}
    write_setups(tmp_path, **{name: [[100, end]] for name, end in ends.items()})
    (axes,) = draw(tmp_path, "curves")
    assert legend(axes) == ["1  b", "2  a", "3  c", "4  e", "5  d"]
    places = {text.get_text(): text.get_position()[1] for text in axes.texts}
    assert sorted(places, key=lambda number: places[number]) == list("12345")
    # Numbers stand at the ends of their lines, but not on top of each other.
    assert places["1"] == pytest.approx(0.045, abs=0.01)
    height = axes.get_window_extent().height / axes.figure.dpi * 72
    ordered = sorted(places.values())
    gaps = [b - a for a, b in zip(ordered, ordered[1:], strict=False)]
    assert min(gaps) * height > 10
    assert ordered[-1] <= 1


def test_plots_on_a_page_share_the_numbers(tmp_path: Path) -> None:
    values = {("rbf", 30): 1.0, ("svc", 30): 2.0, ("rbf", 50): 4.0, ("svc", 50): 3.0}
    write_variants(tmp_path, values)
    options: dict[str, Any] = {"split": ["archive_management"], "plots_per_page": 2}
    first, second = draw(tmp_path, "boxes", **options)
    assert legend(first) == ["1  rbf", "2  svc"]
    # The best setup of each plot is on the left.
    ticks = [
        [label.get_text() for label in a.get_xticklabels()] for a in (first, second)
    ]
    assert ticks == [["1", "2"], ["2", "1"]]


def test_page_is_higher_if_the_legend_needs_much_room(tmp_path: Path) -> None:
    write_setups(tmp_path, rbf=[[1]])
    width, height = draw(tmp_path, "boxes")[0].figure.get_size_inches()
    turned = draw(tmp_path, "boxes", landscape=True)[0].figure.get_size_inches()
    assert tuple(turned) == (height, width)
    names = {f"{number}_{'long_name' * 6}": [[1.0]] for number in range(40)}
    write_setups(tmp_path / "many", **names)
    (axes,) = draw(tmp_path / "many", "boxes")
    figure = axes.figure
    figure.draw_without_rendering()
    assert figure.get_size_inches()[1] > height
    # The plot itself is as high as always.
    assert inches(axes) == inches(draw(tmp_path, "boxes")[0])


@pytest.mark.parametrize("kind", ["curves", "boxes", "times"])
@pytest.mark.parametrize("plots_per_page", [1, 2])
def test_plots_have_the_same_size_on_every_page(
    tmp_path: Path, kind: str, plots_per_page: int
) -> None:
    # Three plots with 1, 2 and 3 setups. The last page has an empty place.
    values = {(f"{name}bf", size): 1.0 for size in (1, 2, 3) for name in "abc"[:size]}
    write_variants(tmp_path, values)
    options: dict[str, Any] = {"plots_per_page": plots_per_page}
    plots = draw(tmp_path, kind, split=["archive_management"], **options)
    assert len(plots) == 3
    assert len({inches(axes) for axes in plots}) == 1


@pytest.mark.parametrize("horizontal", [False, True])
def test_box_plot_has_a_dot_for_each_run_and_the_best_setup_first(
    tmp_path: Path, horizontal: bool
) -> None:
    write_setups(tmp_path, rbf=[[9, 3], [9, 5]], svc=[[9, 1], [9, 2], [9, 2]])
    (axes,) = draw(tmp_path, "boxes", horizontal=horizontal)
    dots = [line.get_data() for line in axes.lines if line.get_marker() == "o"]
    if horizontal:
        assert [text.get_text() for text in axes.texts] == ["svc", "rbf"]
        assert axes.yaxis_inverted()
    else:
        assert legend(axes) == ["1  svc", "2  rbf"]
        dots = [(values, places) for places, values in dots]
    assert [list(values) for values, _ in dots] == [[1, 2, 2], [3, 5]]
    assert [round(places.mean(), 9) for _, places in dots] == [0, 1]


def test_names_stand_beside_the_boxes_if_there_are_many(tmp_path: Path) -> None:
    write_setups(tmp_path, **{f"model_{i:02}": [[float(i)]] for i in range(13)})
    (axes,) = draw(tmp_path, "boxes", horizontal=True)
    assert not axes.texts
    names = [label.get_text() for label in axes.get_yticklabels()]
    assert names == [f"model_{i:02}" for i in range(13)]


def test_bars_show_the_times_one_after_another(tmp_path: Path) -> None:
    write_setups(tmp_path, rbf=[[1, 1, 1]], svc=[[2, 2, 2]])
    final = tmp_path / "svc" / "1" / "final.json"
    content = json.loads(final.read_text())
    del content["evaluation_seconds"]
    final.write_text(json.dumps(content))
    (axes,) = draw(tmp_path, "times")
    bars = [
        (bar.get_x(), bar.get_width()) for group in axes.containers for bar in group
    ]
    expected = [(0, 200), (0, 200), (200, 300), (200, 300), (500, 100), (500, 0)]
    assert bars == [pytest.approx(bar) for bar in expected]
    assert [text.get_text().strip() for text in axes.texts] == [
        "600",
        "500 *",
    ]
    assert "without evaluating" in axes.get_xlabel()


def test_every_value_of_a_part_has_a_plot(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    values = {(name, size): float(size) for name in ("rbf", "svc") for size in (30, 50)}
    write_variants(tmp_path / "sphere", values)
    write_run(tmp_path / "ackley", problem=named("ackley", dimension=2))
    found = read_runs(tmp_path)

    def titles(*split: str, **options: Any) -> list[list[str]]:
        pages, _ = draw_pages(found, "boxes", split=split, **options)
        return [
            [axes.get_title(loc="left").replace("\n", " ") for axes in page.axes]
            for page in pages
        ]

    small, large = "best_measured(max_size=30)", "best_measured(max_size=50)"
    assert titles("archive_management") == [
        ["ackley, most_recent"],
        [f"sphere, {small}"],
        [f"sphere, {large}"],
    ]
    # Each problem starts on a new page.
    assert titles("surrogate", "archive_management", plots_per_page=3) == [
        ["ackley, rbf, most_recent"],
        [f"sphere, rbf, {small}", f"sphere, rbf, {large}", f"sphere, svc, {small}"],
        [f"sphere, svc, {large}"],
    ]
    # A part without differences does not split anything.
    assert titles("optimizer", "strategy") == [["ackley"], ["sphere"]]
    plots = draw(tmp_path, "curves", split=["archive_management"])
    assert lines(plots[-1]) == {"rbf": [50], "svc": [50]}


@pytest.mark.parametrize(
    "landscape,count,columns",
    [(False, 3, 1), (False, 4, 2), (True, 1, 1), (True, 4, 2), (True, 5, 3)],
)
def test_plots_stand_in_columns_if_a_page_has_many(
    tmp_path: Path, landscape: bool, count: int, columns: int
) -> None:
    write_setups(tmp_path, **{f"model_{i}": [[1.0, 1.0]] for i in range(count)})
    options: dict[str, Any] = {"split": ["surrogate"], "plots_per_page": count}
    plots = draw(tmp_path, "curves", landscape=landscape, **options)
    assert len(plots) == count
    assert len({round(axes.get_position().x0, 2) for axes in plots}) == columns
    # Only the lowest plot of every column names the evaluations.
    assert [bool(axes.get_xlabel()) for axes in plots].count(True) == columns


def test_only_the_best_setup_for_each_value_of_a_part_is_shown(tmp_path: Path) -> None:
    values = {("rbf", 30): 4.0, ("rbf", 50): 3.0, ("svc", 30): 1.0, ("svc", 50): 2.0}
    write_variants(tmp_path, values)
    (axes,) = draw(tmp_path, "curves", best="surrogate")
    assert lines(axes) == {
        "svc, best_measured(max_size=30)": [1],
        "rbf, best_measured(max_size=50)": [3],
    }
    # The best one of each plot, not of the whole problem.
    split = ["archive_management"]
    pages = draw(tmp_path, "curves", best="surrogate", split=split)
    assert [lines(axes) for axes in pages] == [
        {"svc": [1], "rbf": [4]},
        {"svc": [2], "rbf": [3]},
    ]
    _, notes = draw_pages(read_runs(tmp_path), "curves", best="surrogate")
    assert "only the setup with the best median" in notes[-1]


def test_lines_are_solid_if_all_on_a_page_have_the_same_style(tmp_path: Path) -> None:
    for strategy, value in (("individual_based", 2.0), ("preselection", 1.0)):
        for name in ("rbf", "svc"):
            write_run(
                tmp_path / strategy / name,
                [value],
                surrogate=named(name),
                strategy=named(strategy),
            )
    (axes,) = draw(tmp_path, "curves")
    assert len({line.get_linestyle() for line in axes.lines[:4]}) == 2
    (axes,) = draw(tmp_path, "curves", best="surrogate")
    assert list(lines(axes)) == ["rbf, preselection", "svc, preselection"]
    assert {line.get_linestyle() for line in axes.lines} == {"-"}


def test_lines_that_look_the_same_are_mentioned(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    write_setups(tmp_path, **{f"model_{i}": [[float(i)]] for i in range(12)})
    assert draw_pages(read_runs(tmp_path), "curves")[1] == ()
    write_setups(tmp_path, model_12=[[12]])
    assert "look the same" in draw_pages(read_runs(tmp_path), "curves")[1][-1]


def test_markers_are_spread_evenly_along_the_axis(tmp_path: Path) -> None:
    write_setups(tmp_path, rbf=[[1.0] * 1001])
    (linear,) = draw(tmp_path, "curves")
    (log,) = draw(tmp_path, "curves", evaluation_scale="log")
    assert (linear.get_xscale(), log.get_xscale()) == ("linear", "log")
    # An index of 0 is the first evaluation.
    assert linear.lines[0].get_markevery() == [100, 300, 500, 700, 900]
    assert log.lines[0].get_markevery() == [0, 6, 30, 124, 500]


def test_ranking_has_a_page_for_the_order_and_one_for_the_choice(
    tmp_path: Path,
) -> None:
    # In the first half of the run, "a" evaluates the best candidates, and later the worst.
    good = [(1, 1, True), (2, 2, True), (3, 3, False), (4, 4, False)]
    bad = [(4, 1, False), (3, 2, False), (2, 3, True), (1, 4, True)]
    everything = [(1, 1, True), (2, 2, True)]
    write_ranked_run(tmp_path / "a", *[good] * 5, *[bad] * 5, surrogate=named("a"))
    write_ranked_run(tmp_path / "b", *[everything] * 10, surrogate=named("b"))
    write_run(tmp_path / "c", [1] * 20, surrogate=None)
    order, choice = draw(tmp_path, "ranking")
    assert lines(order) == {"a": [1] * 5 + [-1] * 5, "b": [1] * 10}
    # Without a surrogate, there is nothing to rank, and "b" evaluates every candidate.
    assert lines(choice) == {"a": [1] * 5 + [0] * 5}
    assert legend(order) == ["1  a", "2  b"] and legend(choice) == ["1  a"]
    # The numbers stand at the ends of the lines.
    places = {text.get_text(): text.get_position()[1] for text in order.texts}
    assert places["1"] < 0.1 and places["2"] > 0.9
    # Two of four candidates are half of the best two by chance.
    (at_random,) = [line for line in choice.lines if line.get_linestyle() == ":"]
    assert list(at_random.get_ydata()) == [0.5, 0.5]
    assert inches(order) == inches(choice)


def test_ranking_without_any_values_is_refused(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    run = write_ranked_run(tmp_path / "a", [(1, 1, True), (2, 2, False)])
    (run / "calculated-fitness.jsonl").unlink()
    with pytest.raises(
        ComparisonError, match="nothing to draw\nsphere: The ranking le"
    ):
        draw_pages(read_runs(tmp_path), "ranking")


def test_heatmap_shows_the_average_place_of_every_combination(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    values = {("rbf", 30): 1.0, ("rbf", 50): 2.0, ("svc", 30): 3.0}
    write_variants(tmp_path / "1", values)
    for problem, on_it in (("ackley", (2.0, 3.0, 1.0)), ("griewank", (2.0, 1.0))):
        for (surrogate, size), value in zip(values, on_it, strict=False):
            write_run(
                tmp_path / problem / f"{surrogate}-{size}",
                [value],
                problem=named(problem, dimension=2),
                surrogate=named(surrogate),
                archive_management=named("best_measured", max_size=size),
            )
    parts = ("surrogate", "archive_management")
    (page,), notes = draw_heatmap(read_runs(tmp_path), *parts)
    (axes,) = page.axes
    names = [label.get_text() for label in axes.get_yticklabels()]
    assert names == ["rbf", "svc"] and axes.yaxis_inverted()
    names = [label.get_text() for label in axes.get_xticklabels()]
    assert names == ["best_measured(max_size=30)", "best_measured(max_size=50)"]
    # Without griewank, where a combination is missing. The last cell stays empty.
    cells = {text.get_position(): text.get_text() for text in axes.texts}
    assert cells == {(0.5, 0.5): "1.5", (1.5, 0.5): "2.5", (0.5, 1.5): "2.0"}
    text = page.get_supxlabel().replace("\n", " ")
    assert "3 combinations, from 1 (always the best) to 3 (always the worst)" in text
    assert "2 of 3 groups. Empty: no runs to compare." in text
    assert notes == ()


def test_heatmap_needs_a_group_with_all_combinations(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    for optimizer, names in (("x", ("rbf", "svc")), ("y", ("rbf", "tabicl"))):
        for name in names:
            write_run(
                tmp_path / optimizer / name,
                optimizer=named(optimizer),
                surrogate=named(name),
                strategy=named(name),
            )
    with pytest.raises(ComparisonError, match="lacks: tabicl with tabicl"):
        draw_heatmap(read_runs(tmp_path), "surrogate", "strategy")


@pytest.mark.parametrize(
    "lowest,scale", [(1.0, "log"), (1.01, "linear"), (0.0, "linear")]
)
@pytest.mark.parametrize("kind,axis", [("curves", "y"), ("boxes", "y")])
def test_scale_is_logarithmic_if_values_differ_much(
    tmp_path: Path, kind: str, axis: str, lowest: float, scale: str
) -> None:
    write_setups(tmp_path, rbf=[[100]], svc=[[lowest]])
    (axes,) = draw(tmp_path, kind)
    assert getattr(axes, f"get_{axis}scale")() == scale
    (axes,) = draw(tmp_path, kind, value_scale="linear")
    assert getattr(axes, f"get_{axis}scale")() == "linear"
    if lowest > 0:
        (axes,) = draw(tmp_path, kind, value_scale="log")
        assert getattr(axes, f"get_{axis}scale")() == "log"
    else:
        with pytest.raises(ComparisonError, match="sphere has values of 0 or below"):
            draw(tmp_path, kind, value_scale="log")


def test_file_is_the_same_for_the_same_runs(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib", reason="needs samabench[plots]")
    write_setups(tmp_path / "runs", rbf=[[3, 1], [3]], svc=[[2, 1]])
    (tmp_path / "runs" / "svc" / "1" / "final.json").unlink()
    found = read_runs(tmp_path / "runs")
    files = [tmp_path / "new" / name for name in ("a.pdf", "b.pdf")]
    first, second = (plot(found, "boxes", file) for file in files)
    assert files[0].read_bytes() == files[1].read_bytes()
    assert first == second
    assert first[0].startswith("sphere: The runs have different budgets")
    assert first[1].startswith("Left out: 1 run\n")
    with pytest.raises(OutputError, match="cannot write"):
        plot(found, "boxes", files[0] / "c.pdf")


BOTH = {"rows": "surrogate", "columns": "strategy"}
TWICE = {"rows": "strategy", "columns": "strategy"}


@pytest.mark.parametrize(
    "kind,options,message",
    [
        ("lines", {}, "kind of plot 'lines'.*: curves, boxes, times, ranking, heatmap"),
        ("curves", {"split": "problem"}, "part 'problem'.*: surrogate, strategy"),
        ("curves", {"value_scale": "cubic"}, "scale 'cubic'.*: auto, linear, log"),
        ("curves", {"evaluation_scale": "auto"}, "scale 'auto'.*: linear, log"),
        ("curves", {"plots_per_page": 2}, "only have several plots if they are split"),
        (
            "curves",
            {"split": "strategy", "plots_per_page": 0},
            "at least 1 plot, not 0",
        ),
        ("curves", {"horizontal": True}, "only boxes can be horizontal, not curves"),
        ("boxes", {"evaluation_scale": "log"}, "only curves have.*not boxes"),
        ("times", {"bands": True}, "only curves have.*not times"),
        ("boxes", {"first_evaluation": 3}, "only curves have.*not boxes"),
        ("times", {"value_scale": "log"}, "times has no logarithmic axis"),
        ("ranking", {"value_scale": "log"}, "ranking has no logarithmic axis"),
        ("boxes", {"columns": "strategy"}, "only a heatmap has rows.*not boxes"),
        ("heatmap", {"rows": "strategy"}, "needs one part.*and another one"),
        ("heatmap", TWICE, "needs one part.*and another one"),
        ("heatmap", BOTH | {"rows": "seed"}, "part 'seed'.*: surrogate, strategy"),
        ("heatmap", BOTH | {"split": "optimizer"}, "cannot be split"),
        ("heatmap", BOTH | {"best": "optimizer"}, "cannot be split"),
        ("heatmap", BOTH | {"value_scale": "log"}, "cannot be split"),
        ("heatmap", BOTH | {"horizontal": True}, "only boxes.*not heatmap"),
        ("heatmap", BOTH | {"bands": True}, "only curves.*not heatmap"),
    ],
)
def test_wrong_options_are_refused(
    tmp_path: Path, kind: str, options: dict[str, Any], message: str
) -> None:
    write_setups(tmp_path, rbf=[[1]])
    with pytest.raises(ComparisonError, match=message):
        plot(read_runs(tmp_path), kind, tmp_path / "a.pdf", **options)


def test_file_has_to_be_a_pdf(tmp_path: Path) -> None:
    write_setups(tmp_path, rbf=[[1]])
    with pytest.raises(ComparisonError, match=r"end in \.pdf, not a\.png"):
        plot(read_runs(tmp_path), "curves", tmp_path / "a.png")


def test_missing_matplotlib_is_reported_with_the_command_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_setups(tmp_path, rbf=[[1]])
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(SAMAbenchError, match="--extra plots") as caught:
        plot(read_runs(tmp_path), "curves", tmp_path / "a.pdf")
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY
