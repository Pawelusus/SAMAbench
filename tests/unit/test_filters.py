from pathlib import Path
from typing import Any

import pytest

from samabench.analysis import FoundRuns, filter_runs, read_runs
from samabench.errors import ComparisonError
from tests.helpers import named, write_run


@pytest.fixture
def found(tmp_path: Path) -> FoundRuns:
    """Four finished runs, one that failed, and one that ended before it began."""
    best, nearest = "best_measured", "nearest_to_candidates"
    runs: dict[str, dict[str, Any]] = {
        "rbf_best30": {"archive_management": named(best, max_size=30)},
        "rbf_best50": {"archive_management": named(best, max_size=50)},
        "rbf_nearest30": {"archive_management": named(nearest, max_size=30)},
        "svc_ackley": {
            "surrogate": named("svc", C=0.1, gamma=None, kernel="rbf"),
            "problem": named("ackley", dimension=2),
        },
        "failed": {"surrogate": named("tabicl")},
    }
    for name, sections in runs.items():
        write_run(tmp_path / name, **sections)
    (tmp_path / "failed" / "final.json").unlink()
    (tmp_path / "unknown").mkdir()
    (tmp_path / "unknown" / "how-it-ran.json").write_text("{}")
    return read_runs(tmp_path)


def names(found: FoundRuns) -> list[str]:
    folders = [run.folder for run in found.runs] + [
        run.folder for run in found.unusable
    ]
    return [folder.name for folder in folders]


@pytest.mark.parametrize(
    "filters,left",
    [
        ("surrogate=svc", ["svc_ackley"]),
        (["surrogate=svc", "surrogate=tabicl"], ["svc_ackley", "failed"]),
        ("archive_management=best_measured", ["rbf_best30", "rbf_best50"]),
        ("archive_management.max_size=30", ["rbf_best30", "rbf_nearest30"]),
        (
            ["archive_management=best_measured", "archive_management.max_size=30"],
            ["rbf_best30"],
        ),
        ("problem=ackley", ["svc_ackley"]),
        ("surrogate.C=0.10", ["svc_ackley"]),
        ("surrogate.gamma=null", ["svc_ackley"]),
        ("surrogate.kernel=rbf", ["svc_ackley"]),
    ],
)
def test_equal_keys_are_alternatives_and_others_must_match_together(
    found: FoundRuns, filters: str | list[str], left: list[str]
) -> None:
    # The run without a known setup could be any of them.
    assert names(filter_runs(found, filters)) == [*left, "unknown"]


def test_functions_of_coco_are_found_by_their_short_and_full_names(
    tmp_path: Path,
) -> None:
    write_run(tmp_path / "sphere")
    for instance in (1, 3):
        function = named("bbob", function=21, instance=instance, dimension=10)
        write_run(tmp_path / f"instance{instance}", problem=function)
    found = read_runs(tmp_path)
    assert names(filter_runs(found, "problem=bbob")) == ["instance1", "instance3"]
    assert names(filter_runs(found, "problem=bbob_f21_i3_d10")) == ["instance3"]
    with pytest.raises(ComparisonError, match="bbob_f21_i1_d10, bbob_f21_i3_d10, sph"):
        filter_runs(found, "problem=bbob_f21_i2_d10")


def test_no_filter_keeps_everything(found: FoundRuns) -> None:
    assert names(filter_runs(found, [])) == names(found)


@pytest.mark.parametrize(
    "filters,message",
    [
        ("rbf", "PART=VALUE"),
        ("model=rbf", "unknown part 'model'.*problem, surrogate, strategy"),
        ("surrogate=scv", "surrogate=scv; the values found are: rbf, svc, tabicl$"),
        (["surrogate=rbf", "surrogate=scv"], "no run has surrogate=scv"),
        ("archive_management.max_size=99", ": 20, 30, 50$"),
        ("surrogate.c=1", "the parameters found are: surrogate.C, surrogate.gamma, "),
        (
            ["surrogate=svc", "problem=sphere"],
            "that matches surrogate=svc has problem=sphere; .*: ackley$",
        ),
    ],
)
def test_filter_that_leaves_nothing_says_what_exists(
    found: FoundRuns, filters: str | list[str], message: str
) -> None:
    with pytest.raises(ComparisonError, match=message):
        filter_runs(found, filters)
