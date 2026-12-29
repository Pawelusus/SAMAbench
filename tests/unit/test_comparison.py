import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from samabench.analysis import Comparison, compare, filter_runs, read_runs
from samabench.analysis.tables import Table
from samabench.errors import ComparisonError, OutputError
from tests.helpers import named, write_ranked_run, write_run


def write_setup(
    folder: Path, name: str, *runs: Sequence[float], **sections: Any
) -> None:
    """Write one run for each list of objective values, with the seeds 1, 2 and so on."""
    sections = {"surrogate": named(name)} | sections
    for seed, objectives in enumerate(runs, start=1):
        write_run(folder / name / f"seed-{seed}", objectives, seed=seed, **sections)


def table(comparison: Comparison, name: str) -> Table:
    """Find a table of the first problem."""
    (found,) = [one for one in comparison.problems[0].tables if one.name == name]
    return found


def rows(comparison: Comparison, name: str) -> list[tuple[str, ...]]:
    return list(table(comparison, name).rows)


def update(file: Path, *keys: str, value: object) -> None:
    """Change one value in a JSON file."""
    content = json.loads(file.read_text())
    place = content
    for key in keys[:-1]:
        place = place[key]
    place[keys[-1]] = value
    file.write_text(json.dumps(content))


def test_setups_are_placed_by_their_median(tmp_path: Path) -> None:
    write_setup(tmp_path, "worst", [9, 7], [9, 8])
    write_setup(tmp_path, "narrow", [9, 2], [2, 9])
    write_setup(tmp_path, "wide", [9, 1], [3, 9])
    comparison = compare(read_runs(tmp_path))
    assert table(comparison, "results").title == "Final results (lower is better)"
    assert rows(comparison, "results") == [
        ("1.5", "narrow", "2", "2.00", "2.00 to 2.00"),
        ("1.5", "wide", "2", "2.00", "1.50 to 2.50"),
        ("3", "worst", "2", "7.50", "7.25 to 7.75"),
    ]


def test_every_setup_is_tested_against_every_other(tmp_path: Path) -> None:
    write_setup(tmp_path, "a", [2], [2], [2], [8], [9])
    write_setup(tmp_path, "b", [1], [3], [3], [3], [8])
    write_setup(tmp_path, "c", *[[11]] * 5)
    comparison = compare(read_runs(tmp_path), pairs=True)
    first = table(comparison, "comparison")
    assert first.title.endswith("(a against each other one)")
    # Of the 252 ways to divide ten ranks, two are as clear as a win in every comparison.
    # With three tests, p is 3 x 2 / 252.
    assert first.rows == (
        ("b", "+1.00", "50% (12.5/25)", "1.000", "no"),
        ("c", "+9.00", "100% (25/25)", "0.024", "yes"),
    )
    assert first.note == ""
    assert rows(comparison, "pairs") == [
        ("1", "a", "-", "50% 1.000", "100% 0.024"),
        ("2", "b", "50% 1.000", "-", "100% 0.024"),
        ("3", "c", "0% 0.024", "0% 0.024", "-"),
    ]


def test_average_places_need_runs_on_every_problem(tmp_path: Path) -> None:
    lower = {"problem": named("ackley", dimension=2)}
    higher = {"problem": named("sphere", dimension=2), "direction": "maximize"}
    for name, on_ackley, on_sphere in (("a", 5, 7), ("b", 5, 6), ("c", 6, 8)):
        write_setup(tmp_path / "1", name, [on_ackley], **lower)
        write_setup(tmp_path / "2", name, [on_sphere], **higher)
    write_setup(tmp_path / "1", "d", [1], **lower)
    found = read_runs(tmp_path)
    everything = compare(found).all_problems
    assert everything is not None
    assert (everything.head["Problems"], everything.head["Setups"]) == ("2", "3")
    (places,) = everything.tables
    # Without d, the places on ackley are 1.5, 1.5 and 3.
    assert places.rows == (("1.75", "a"), ("2.00", "c"), ("2.25", "b"))
    assert "Here are 3 setups and 2 problems." in places.note
    assert everything.notes == (
        "Setups that did not run on every problem:\n   d: no runs on sphere",
    )
    assert compare(filter_runs(found, ["problem=ackley"])).all_problems is None
    alone = compare(filter_runs(found, ["surrogate=a"]))
    assert [one.name for one in alone.problems[0].tables] == ["results", "target"]
    assert "only one setup" in alone.problems[0].notes[-1]
    assert alone.all_problems is not None and alone.all_problems.tables == ()
    assert "at least two setups" in alone.all_problems.notes[-1]


@pytest.mark.parametrize(
    "rule,described,expected",
    [
        ("median", "4.00", [("2 of 2", "2"), ("2 of 2", "1"), ("0 of 2", "-")]),
        ("weakest", "7.50", [("2 of 2", "1"), ("2 of 2", "1"), ("1 of 2", "3")]),
    ],
)
def test_only_runs_that_reach_the_target_count_for_the_average(
    tmp_path: Path, rule: str, described: str, expected: list[tuple[str, str]]
) -> None:
    write_setup(tmp_path, "a", [5, 1, 9], [5, 3, 9])
    write_setup(tmp_path, "b", [4, 9, 9], [4, 9, 9])
    write_setup(tmp_path, "c", [9, 9, 9], [9, 9, 6])
    comparison = compare(read_runs(tmp_path), target=rule)
    title = table(comparison, "target").title
    assert title.endswith(f"(target: {described}, rule: {rule})")
    assert [row[1:] for row in rows(comparison, "target")] == expected


def test_higher_is_better_for_a_maximized_problem(tmp_path: Path) -> None:
    for name, objectives in {"low": [1, 2], "high": [5, 1]}.items():
        write_run(
            tmp_path / name, objectives, direction="maximize", surrogate=named(name)
        )
    comparison = compare(read_runs(tmp_path), target="weakest")
    assert "(higher is better)" in table(comparison, "results").title
    assert [row[:4] for row in rows(comparison, "results")] == [
        ("1", "high", "1", "5.00"),
        ("2", "low", "1", "2.00"),
    ]
    assert rows(comparison, "comparison") == [
        ("low", "-3.00", "100% (1/1)", "1.000", "no")
    ]
    assert rows(comparison, "target") == [
        ("high", "1 of 1", "1"),
        ("low", "1 of 1", "2"),
    ]


def test_runs_that_are_left_out_are_counted_and_listed(tmp_path: Path) -> None:
    write_setup(tmp_path / "study", "rbf", [3, 1], [3, 2], [3, 3])
    write_setup(tmp_path / "study", "svc", [3, 4], [3, 5])
    # An earlier attempt of a run that is finished is not a missing run.
    write_setup(tmp_path / "study-unfinished", "svc", [3, 4])
    for folder in ("study/rbf/seed-3", "study-unfinished/svc/seed-1"):
        (tmp_path / folder / "final.json").unlink()
    (tmp_path / "unknown").mkdir()
    (tmp_path / "unknown" / "how-it-ran.json").write_text("{}")
    comparison = compare(read_runs(tmp_path))
    assert [row[2] for row in rows(comparison, "results")] == ["2 (1 left out)", "2"]
    assert comparison.notes == (
        "Left out: 2 runs\n"
        f"   {tmp_path}/study/rbf/seed-3: unfinished\n"
        f"   {tmp_path}/unknown: ended before it began",
    )


def test_runs_are_cut_to_the_smallest_budget_on_their_problem(tmp_path: Path) -> None:
    ackley = {"problem": named("ackley", dimension=2)}
    write_setup(tmp_path / "1", "rbf", [5, 4, 1], **ackley)
    write_setup(tmp_path / "1", "svc", [5, 3], [5, 3, 2], **ackley)
    write_setup(tmp_path / "2", "rbf", [5, 4, 1])
    write_setup(tmp_path / "2", "svc", [5, 3, 2])
    comparison = compare(read_runs(tmp_path))
    first, second = comparison.problems
    assert (first.problem, first.head["Compared after"]) == ("ackley", "2 evaluations")
    assert [row[3] for row in first.tables[0].rows] == ["3.00", "4.00"]
    assert first.notes == (
        "The runs have different budgets: 2 runs with 3, 1 run with 2 evaluations. All "
        f"are compared after 2. The shortest: {tmp_path}/1/svc/seed-1",
        "The setups have different numbers of runs, from 1 to 2.",
    )
    assert (second.problem, second.head["Compared after"]) == (
        "sphere",
        "3 evaluations",
    )
    assert [row[3] for row in second.tables[0].rows] == ["1.00", "2.00"]
    assert second.notes == ()


def test_every_differing_part_has_a_column(tmp_path: Path) -> None:
    for number, (surrogate, size) in enumerate([("rbf", 30), ("rbf", 50), ("svc", 30)]):
        rule = named("best_measured", max_size=size)
        write_run(
            tmp_path / str(number),
            [number],
            surrogate=named(surrogate),
            archive_management=rule,
        )
    found = filter_runs(read_runs(tmp_path), "problem=sphere")
    comparison = compare(filter_runs(found, ["optimizer=random_search"]))
    (one,) = comparison.problems
    assert one.tables[0].columns[1:3] == ("surrogate", "archive_management")
    assert [row[1:3] for row in one.tables[0].rows] == [
        ("rbf", "best_measured(max_size=30)"),
        ("rbf", "best_measured(max_size=50)"),
        ("svc", "best_measured(max_size=30)"),
    ]
    assert one.head == {
        "Compared after": "1 evaluation",
        "Setups": "3",
        "Comparisons": "3 (every setup with every other)",
        "Filter": "problem=sphere, optimizer=random_search",
        "The same in all": "individual_based, random_search, every_iteration, uniform",
    }


def test_different_medians_never_look_the_same(tmp_path: Path) -> None:
    values = (1e-9, 0.5, 861.2, 861.4, 123456.0, 5e6)
    for size, value in enumerate(values, start=1):
        rule = named("most_recent", max_size=size)
        write_run(tmp_path / str(size), [value], archive_management=rule)
    medians = [row[3] for row in rows(compare(read_runs(tmp_path)), "results")]
    assert medians == ["1.000e-09", "0.5000", "861.2", "861.4", "123456", "5.000e+06"]


def test_different_software_is_named(tmp_path: Path) -> None:
    write_setup(tmp_path, "rbf", [1], [1])
    write_setup(tmp_path, "svc", [2])
    write_setup(tmp_path, "tabicl", [3], [3])
    assert compare(read_runs(tmp_path)).notes == ()
    new = tmp_path / "rbf" / "seed-2" / "provenance.json"
    # The revision of this model is the version of SciPy, so it is not named again.
    update(new, "software", "packages", "scipy", value="1.19.0")
    update(new, "surrogate", "revision", value="1.19.0")
    # A package that is missing elsewhere is no difference.
    update(new, "software", "packages", "torch", value="2.14.1")
    update(new, "experiment", "source", "git_commit", value="fedcba9876")
    update(new, "experiment", "source", "uncommitted_changes", value=True)
    # An installed copy of SAMAbench has no commit, which is no difference either.
    installed = tmp_path / "svc" / "seed-1" / "provenance.json"
    update(installed, "experiment", "source", "git_commit", value=None)
    for seed in (1, 2):
        file = tmp_path / "tabicl" / f"seed-{seed}" / "provenance.json"
        update(file, "surrogate", "revision", value=f"hash-{seed}-and-more")
    assert compare(read_runs(tmp_path)).notes == (
        "The runs were made with different versions:\n"
        "   scipy: 1.18.1 in 3 setups, 1.19.0 in 1 setup\n"
        "   samabench commit: 0123456 in 2 setups, fedcba9 in 1 setup\n"
        "   some model: hash-1- in 1 setup, hash-2- in 1 setup\n"
        "   more than one version within 2 setups",
        "The code of SAMAbench had uncommitted changes in 1 run.",
    )


def test_times_are_the_median_of_the_runs_for_one_evaluation(tmp_path: Path) -> None:
    write_setup(tmp_path, "rbf", [1, 1], [1, 1], [1, 1])
    write_setup(tmp_path, "svc", [2, 2], [2, 2])
    without: dict[str, Any] = {"strategy": named("baseline"), "normalization": None}
    without |= {"training_strategy": None, "archive_management": None}
    write_run(tmp_path / "none", [3, 3], surrogate=None, **without)
    for seed, seconds in enumerate((0.5, 4.0, 1.0), start=1):
        final = tmp_path / "rbf" / f"seed-{seed}" / "final.json"
        update(final, "surrogate_seconds", "fit", value=seconds)
        update(final, "surrogate_seconds", "predict", value=seconds / 1000)
        update(final, "evaluation_seconds", value=seconds * 10)
    # Runs of older versions do not have this time.
    for name in ("svc/seed-1", "svc/seed-2", "rbf/seed-3"):
        final = tmp_path / name / "final.json"
        content = json.loads(final.read_text())
        del content["evaluation_seconds"]
        final.write_text(json.dumps(content))
    # A part of the budget can stay unused, so it is not the number of evaluations.
    for file in tmp_path.rglob("resolved-config.json"):
        update(file, "experiment", "evaluation_budget", value=3)
    found = read_runs(tmp_path)
    assert "times" not in [one.name for one in compare(found).problems[0].tables]
    comparison = compare(found, times=True)
    assert table(comparison, "times").columns[-3:] == (
        "Fitting",
        "Predicting",
        "Evaluating",
    )
    assert [row[-3:] for row in rows(comparison, "times")] == [
        ("500", "0.500", "11250"),
        ("300", "450", "not saved"),
        ("-", "-", "150"),
    ]
    assert comparison.problems[0].notes == (
        "The setups have different numbers of runs, from 1 to 3.",
    )


def test_conditions_that_change_the_times_are_named(tmp_path: Path) -> None:
    write_setup(tmp_path, "rbf", [1, 1], [1, 1])
    write_setup(tmp_path, "svc", [2, 2])
    write_setup(tmp_path, "tabicl", [3] * 10)
    update(tmp_path / "rbf/seed-1/how-it-ran.json", "runs_at_once", value=12)
    (tmp_path / "rbf/seed-2/how-it-ran.json").unlink()
    provenance = tmp_path / "svc/seed-1/provenance.json"
    update(provenance, "hardware", "cpu_model", value="another processor")
    update(provenance, "surrogate", "device", value="cuda")
    found = read_runs(tmp_path)
    comparison = compare(found, times=True)
    # All evaluations count, even those after the common budget of 2.
    assert [row[-1] for row in rows(comparison, "times")] == ["150", "150", "30.0"]
    assert comparison.problems[0].notes[-1] == (
        "The times cannot be compared directly, because the runs differ in:\n"
        "   budget: 2 in 2 setups, 10 in 1 setup\n"
        "   processor: another processor in 1 setup, some processor in 2 setups\n"
        "   device: cpu in 2 setups, cuda in 1 setup\n"
        "   runs at once: 4 in 2 setups, 12 in 1 setup, unknown in 1 setup\n"
        "   threads: 1 in 3 setups, unknown in 1 setup\n"
        "   more than one value within 1 setup"
    )
    assert "times" not in str(compare(found))


def test_ranking_has_a_row_for_every_setup(tmp_path: Path) -> None:
    # The predictions are right, but only one of the two best candidates was evaluated.
    chosen = [(i, i, i in (1, 3)) for i in range(1, 6)]
    everything = [(1, 1, True), (2, 2, True)]
    write_ranked_run(tmp_path / "a", chosen, surrogate=named("a"))
    write_ranked_run(tmp_path / "b", everything, surrogate=named("b"))
    write_run(tmp_path / "c", [5, 5], surrogate=None, strategy=named("baseline"))
    found = read_runs(tmp_path)
    assert "ranking" not in str(compare(found))
    comparison = compare(found, ranking=True)
    assert [(row[0], *row[2:]) for row in rows(comparison, "ranking")] == [
        ("a", "1.00", "1.0 of 2", "0.8"),
        ("b", "1.00", "-", "-"),
        ("none", "-", "-", "-"),
    ]
    alone = compare(filter_runs(found, ["surrogate=none"]), ranking=True)
    assert "ranking" not in [one.name for one in alone.problems[0].tables]
    assert "no ranking" in alone.problems[0].notes[-1]


def test_nothing_to_compare_is_an_error(tmp_path: Path) -> None:
    (write_run(tmp_path / "run") / "final.json").unlink()
    found = read_runs(tmp_path)
    with pytest.raises(ComparisonError, match="Left out: 1 run\n.*run: unfinished"):
        compare(found)
    with pytest.raises(ComparisonError, match="'best'.*: median, weakest"):
        compare(found, target="best")


def test_every_table_gets_a_latex_file(tmp_path: Path) -> None:
    for size in (1, 2):
        problem = named("sphere", dimension=size)
        for name, value in {"tabicl_classifier": 1, "svc": 2}.items():
            folder = tmp_path / "runs" / str(size)
            write_setup(folder, name, *[[value]] * 8, problem=problem)
    comparison = compare(read_runs(tmp_path / "runs"))
    files = comparison.write_latex(tmp_path / "new" / "tables")
    assert files == comparison.write_latex(tmp_path / "new" / "tables")
    assert [file.name for file in files] == [
        "sphere-dimension-1-results.tex",
        "sphere-dimension-1-comparison.tex",
        "sphere-dimension-1-target.tex",
        "sphere-dimension-2-results.tex",
        "sphere-dimension-2-comparison.tex",
        "sphere-dimension-2-target.tex",
        "average-places.tex",
    ]
    lines = files[0].read_text().splitlines()
    assert lines[:2] == [
        "% sphere(dimension=1): Final results (lower is better)",
        "% Compared after: 1 evaluation",
    ]
    assert r"1 & tabicl\_classifier & 8 & 1.00 & 1.00 to 1.00 \\" in lines
    row = r"svc & +1.00 & 100\% (64/64) & \textless{}0.001 & yes \\"
    assert row in files[1].read_text().splitlines()
    assert "% There is no Friedman test" in files[-1].read_text()
    with pytest.raises(OutputError, match="cannot write the tables"):
        comparison.write_latex(files[0])
