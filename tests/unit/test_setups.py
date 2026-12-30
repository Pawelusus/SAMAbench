from pathlib import Path
from typing import Any

import pytest

from samabench.analysis.setups import (
    PARTS,
    Component,
    Setup,
    differing_parts,
    folder_names,
    label_components,
    problem_of,
    setup_of,
)
from samabench.config.loader import load_config
from tests.helpers import WITH_SURROGATE, config, named


def settings(folder: Path, **sections: Any) -> Any:
    """Read a config with a surrogate, with some sections replaced."""
    data = config(folder / "config.json", folder) | WITH_SURROGATE
    data["experiment"] |= sections.pop("experiment", {})
    return load_config(data | sections)


def setup(folder: Path, model_id: str = "cubic", **sections: Any) -> Setup:
    return setup_of(settings(folder, **sections), model_id)


SPACE = named("continuous_space", lower=[-9, -9], upper=[9, 9])


@pytest.mark.parametrize(
    "sections",
    [
        {
            "experiment": {
                "name": "other",
                "seed": 1,
                "evaluation_budget": 9,
                "snapshot_interval": None,
                "output_dir": "other",
            }
        },
        {"surrogate": named("rbf", device="cuda")},
        {"problem": named("ackley", dimension=2), "space": SPACE},
    ],
    ids=["experiment", "device", "problem"],
)
def test_runs_that_differ_only_in_this_have_the_same_setup(
    tmp_path: Path, sections: dict[str, Any]
) -> None:
    assert len({setup(tmp_path), setup(tmp_path, **sections)}) == 1


@pytest.mark.parametrize(
    "part,sections",
    [
        ("surrogate", {"surrogate": named("svc")}),
        ("surrogate", {"surrogate": named("rbf", smoothing=0.1)}),
        (
            "surrogate",
            {"normalization": {"features": "identity", "targets": "standard"}},
        ),
        (
            "surrogate",
            {"normalization": {"features": "unit_cube", "targets": "identity"}},
        ),
        ("surrogate", {"model_id": "linear"}),
        ("strategy", {"strategy": named("preselection")}),
        (
            "archive_management",
            {"archive_management": named("most_recent", max_size=9)},
        ),
        ("optimizer", {"optimizer": named("random_search", batch_size=2)}),
        ("training_strategy", {"training_strategy": named("periodic_iterations")}),
        ("initial_design", {"initial_design": named("sobol", size=1)}),
    ],
)
def test_setups_differ_in_the_part_that_was_changed(
    tmp_path: Path, part: str, sections: dict[str, Any]
) -> None:
    before, after = setup(tmp_path), setup(tmp_path, **sections)
    differing = [p for p in PARTS if getattr(before, p) != getattr(after, p)]
    assert differing == [part]


def test_run_without_a_surrogate_has_the_surrogate_none(tmp_path: Path) -> None:
    baseline = setup_of(load_config(config(tmp_path / "a.json", tmp_path)), None)
    nothing = Component("none", {})
    assert baseline.surrogate == nothing
    assert baseline.training_strategy == baseline.archive_management == nothing


@pytest.mark.parametrize(
    "sections", [{"problem": named("sphere", dimension=3)}, {"space": SPACE}]
)
def test_problem_includes_its_parameters_and_the_space(
    tmp_path: Path, sections: dict[str, Any]
) -> None:
    problem = problem_of(settings(tmp_path))
    assert problem == problem_of(settings(tmp_path))
    assert problem != problem_of(settings(tmp_path, **sections))


def test_equal_setups_are_told_by_their_surrogate(tmp_path: Path) -> None:
    assert differing_parts([setup(tmp_path), setup(tmp_path)]) == ("surrogate",)


@pytest.mark.parametrize(
    "components,labels",
    [
        (
            [("best", {"max_size": 30}), ("recent", {"max_size": 50})],
            ["best", "recent"],
        ),
        (
            [("best", {"max_size": 30, "x": 1}), ("best", {"max_size": 50, "x": 1})],
            ["best(max_size=30)", "best(max_size=50)"],
        ),
        (
            [("svc", {"C": 1.0, "gamma": "scale"}), ("svc", {"C": 1.0, "gamma": None})],
            ["svc(gamma=scale)", "svc(gamma=null)"],
        ),
        ([("rbf", {}), ("rbf", {"smoothing": 0.1})], ["rbf", "rbf(smoothing=0.1)"]),
        (
            [
                ("sphere", {"dimension": 1, "space.lower": [0]}),
                ("sphere", {"dimension": 2, "space.lower": [0, 0]}),
            ],
            ["sphere(dimension=1)", "sphere(dimension=2)"],
        ),
        (
            [
                ("sphere", {"dimension": 1, "space.lower": [0]}),
                ("sphere", {"dimension": 1, "space.lower": [2]}),
            ],
            ["sphere(space.lower=[0])", "sphere(space.lower=[2])"],
        ),
        (
            [
                ("bbob", {"function": 21, "instance": 1, "dimension": 10}),
                ("bbob", {"function": 21, "instance": 3, "dimension": 10}),
            ],
            ["bbob_f21_i1_d10", "bbob_f21_i3_d10"],
        ),
    ],
    ids=[
        "other names",
        "differing only",
        "text",
        "missing",
        "own first",
        "space",
        "COCO",
    ],
)
def test_parameters_are_shown_only_where_names_are_equal(
    components: list[tuple[str, dict[str, Any]]], labels: list[str]
) -> None:
    found = [Component(name, parameters) for name, parameters in components]
    # A component that occurs again needs no parameters to be told from itself.
    assert label_components(found + found) == dict(zip(found, labels, strict=True))


def test_folder_names_show_only_what_is_needed(tmp_path: Path) -> None:
    first = setup(tmp_path)
    assert folder_names([first, first]) == {
        first: "rbf-individual_based-most_recent-random_search"
    }
    more = setup(tmp_path, surrogate=named("rbf", smoothing=0.5, kernel="a, b"))
    later = setup(tmp_path, training_strategy=named("periodic_iterations"))
    assert list(folder_names([first, more, later]).values()) == [
        "rbf-individual_based-most_recent-random_search-every_iteration",
        "rbf-kernel-a-b-smoothing-0_5-individual_based-most_recent-random_search"
        "-every_iteration",
        "rbf-individual_based-most_recent-random_search-periodic_iterations",
    ]
