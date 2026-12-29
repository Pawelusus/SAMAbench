import json
from pathlib import Path
from typing import Any

import pytest

from samabench.analysis import compare, read_runs
from samabench.analysis.comparison import ProblemComparison
from samabench.errors import ComparisonError
from tests.helpers import named, write_run

ACKLEY = named("ackley", dimension=2)


def write_setup(folder: Path, *results: float, **sections: Any) -> None:
    """Write one run for each result, with the seeds 1, 2 and so on."""
    for seed, result in enumerate(results, start=1):
        write_run(folder / str(seed), [result], seed=seed, **sections)


def compare_by(folder: Path, part: str) -> ProblemComparison:
    """Compare the values of a part in all runs of a folder."""
    comparison = compare(read_runs(folder), by=part)
    assert comparison.problems == () and comparison.all_problems is not None
    return comparison.all_problems


def test_values_are_compared_in_setups_that_are_equal_in_everything_else(
    tmp_path: Path,
) -> None:
    for name, on_sphere, on_ackley in (("a", 1, 2), ("b", 2, 1), ("c", 3, 3)):
        chosen = {"optimizer": named(name)}
        write_setup(tmp_path / "1" / name, *[on_sphere] * 3, **chosen)
        write_setup(tmp_path / "2" / name, *[on_ackley] * 3, problem=ACKLEY, **chosen)
    # A third group, without c.
    for name, result in (("a", 1), ("b", 2)):
        chosen = {"optimizer": named(name), "strategy": named("preselection")}
        write_setup(tmp_path / "3" / name, *[result] * 3, **chosen)
    places, pairs, on_problems = compare_by(tmp_path, "optimizer").tables
    assert places.title == (
        "Average places by optimizer (2 of 3 groups, all with strategy=individual_based)"
    )
    assert places.rows == (("1.50", "a"), ("1.50", "b"), ("3.00", "c"))
    # In each group, 20 ways divide the runs. The two groups with c have 20 x 20 ways, and
    # only two are as clear as a win in every comparison. With three tests, p is 6 / 400. In
    # 4968 of the 8000 ways of three groups, a and b are closer than here.
    assert pairs.rows == (
        ("a", "b", "3", "67% (18/27)", "0.379", "2 of 3"),
        ("a", "c", "2", "100% (18/18)", "0.015", "2 of 2"),
        ("b", "c", "2", "100% (18/18)", "0.015", "2 of 2"),
    )
    assert on_problems.columns == ("First", "Second", "ackley", "sphere")
    assert on_problems.rows == (
        ("a", "b", "0% (0/9)", "100% (18/18)"),
        ("a", "c", "100% (9/9)", "100% (9/9)"),
        ("b", "c", "100% (9/9)", "100% (9/9)"),
    )


def test_better_value_stands_first_also_if_higher_is_better(tmp_path: Path) -> None:
    for name, result in (("a", 1), ("b", 2)):
        chosen = {"optimizer": named(name), "direction": "maximize"}
        write_setup(tmp_path / name, result, **chosen)
    # Only one problem, so there is no table for every problem.
    places, pairs = compare_by(tmp_path, "optimizer").tables
    assert places.rows == (("1.00", "b"), ("2.00", "a"))
    assert pairs.rows == (("b", "a", "1", "100% (1/1)", "1.000", "1 of 1"),)


SAME = "it would use the same groups as the one with all surrogates"


@pytest.mark.parametrize(
    "groups,titles,reasons",
    [
        (
            ["r1 r2 c1 c2", "r1 r2", "c1 c2"],
            [
                "regression (2 of 3 groups)",
                "classification (2 of 3 groups)",
                "all together (1 of 3 groups, all with strategy=0)",
            ],
            [],
        ),
        (
            ["r1 r2 c1 c2", "r1 r2"],
            [
                "regression (2 of 2 groups)",
                "all together (1 of 2 groups, all with strategy=0)",
            ],
            [f"the classification surrogates alone: {SAME}"],
        ),
        (
            ["r1 r2 c1"],
            ["(1 of 1 group)"],
            [
                f"the regression surrogates alone: {SAME}",
                "the classification surrogates alone: there is only one",
            ],
        ),
        (["r1 r2", "r1 r2"], ["(2 of 2 groups)"], []),
        (
            ["r1 c1 c2", "r2 c1"],
            ["classification (1 of 2 groups, all with strategy=0)"],
            [
                "the regression surrogates alone: No group has all 2 of them. The fullest "
                "one lacks: r2.",
                "the average places of every surrogate. No group has all 4 of them. The "
                "fullest one lacks: r2.",
            ],
        ),
    ],
)
def test_surrogates_that_predict_the_same_have_a_table_of_their_own(
    tmp_path: Path, groups: list[str], titles: list[str], reasons: list[str]
) -> None:
    for number, names in enumerate(groups):
        for result, name in enumerate(names.split()):
            folder = tmp_path / str(number) / name
            chosen = {"surrogate": named(name), "strategy": named(str(number))}
            write_setup(folder, result, **chosen)
            score = 0.5 if name.startswith("c") else None
            line = json.dumps({"predicted_score": score})
            (folder / "1" / "predictions.jsonl").write_text(line)
    found = compare_by(tmp_path, "surrogate")
    *places, pairs = found.tables
    start = "Average places by surrogate"
    assert [
        one.title.removeprefix(start).removeprefix(",").strip() for one in places
    ] == titles
    missing = [note for note in found.notes if note.startswith("There is no table")]
    assert [
        note.removeprefix("There is no table for ").removeprefix(
            "There is no table with "
        )
        for note in missing
    ] == reasons
    # Every two surrogates that are in a group together are compared.
    together = {frozenset({a, b}) for g in groups for a in g.split() for b in g.split()}
    assert {frozenset(row[:2]) for row in pairs.rows} == {
        pair for pair in together if len(pair) == 2
    }


def test_values_without_a_partner_are_mentioned(tmp_path: Path) -> None:
    for strategy, names in (("x", "ab"), ("y", "bc"), ("z", "d")):
        for name in names:
            chosen = {"optimizer": named(name), "strategy": named(strategy)}
            write_setup(tmp_path / strategy / name, 1, **chosen)
    notes = compare_by(tmp_path, "optimizer").notes
    assert notes[0] == (
        "Left out, because no other setup differs from them only in optimizer: d"
    )
    assert notes[-1] == (
        "Never in the same group, so they cannot be compared:\n   a and c"
    )


def test_comparison_by_a_part_is_refused_if_it_has_no_groups(tmp_path: Path) -> None:
    for name, strategy in (("a", "x"), ("b", "y")):
        chosen = {"optimizer": named(name), "strategy": named(strategy)}
        write_setup(tmp_path / name, 1, **chosen)
    found = read_runs(tmp_path)
    with pytest.raises(ComparisonError, match="no two setups differ only in optimizer"):
        compare(found, by="optimizer")
    with pytest.raises(ComparisonError, match="all chosen runs have the same surrog"):
        compare(found, by="surrogate")
    with pytest.raises(ComparisonError, match="part 'problem'.*: surrogate, strategy"):
        compare(found, by="problem")
    for option in (
        {"target": "weakest"},
        {"pairs": True},
        {"times": True},
        {"ranking": True},
    ):
        with pytest.raises(ComparisonError, match="by optimizer has tables of its own"):
            compare(found, by="optimizer", **option)
