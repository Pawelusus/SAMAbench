import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from samabench.config.model import parse_config
from samabench.errors import ComponentError, IssueCode
from samabench.runner.build import RunComponents, build_components
from tests.helpers import config

SPHERE_SPACE = {
    "name": "continuous_space",
    "parameters": {"lower": [-5, -5], "upper": [5, 5]},
}


def build(folder: Path, **sections: Any) -> RunComponents:
    """Build the components of a valid config with some sections replaced."""
    data = config(folder / "config.json", folder / "out") | sections
    return build_components(parse_config(json.dumps(data)))


def test_space_of_the_problem_is_used_and_recorded(tmp_path: Path) -> None:
    left_out = build(tmp_path, space=None)
    spelled_out = build(tmp_path, space=SPHERE_SPACE)
    corners = np.array([[-5.0, 5.0], [-5.1, 0.0]])
    assert left_out.space.contains(corners).tolist() == [True, False]
    assert left_out.resolved_config["space"] == {
        "name": "continuous_space",
        "parameters": {"lower": [-5.0, -5.0], "upper": [5.0, 5.0]},
    }
    assert left_out.resolved_config == spelled_out.resolved_config


def test_space_of_the_config_replaces_the_one_of_the_problem(tmp_path: Path) -> None:
    space = {**SPHERE_SPACE, "parameters": {"lower": [-100, 0], "upper": [100, 1]}}
    parts = build(tmp_path, space=space)
    assert parts.space.contains(np.array([[99.0, 0.5]])).all()
    assert parts.optimizer.space is parts.space


def test_resolved_config_is_json_and_includes_the_defaults(tmp_path: Path) -> None:
    parts = build(tmp_path, optimizer={"name": "random_search", "parameters": {}})
    resolved = parts.resolved_config
    assert resolved["optimizer"]["parameters"] == {"batch_size": 1}
    assert resolved["experiment"]["evaluation_budget"] == 5
    assert parse_config(json.dumps(resolved)).model_dump(mode="json") == resolved


@pytest.mark.parametrize("name", ["uniform", "latin_hypercube", "sobol"])
def test_initial_design_does_not_depend_on_the_optimizer(
    tmp_path: Path, name: str
) -> None:
    design = {"name": name, "parameters": {"size": 8}}
    designs = []
    for batch_size in (1, 5):
        optimizer = {"name": "random_search", "parameters": {"batch_size": batch_size}}
        parts = build(tmp_path, initial_design=design, optimizer=optimizer)
        parts.optimizer.ask()
        designs.append(parts.initial_design.generate(parts.space))
    assert np.array_equal(designs[0], designs[1])


@pytest.mark.parametrize(
    "role,code",
    [
        ("problem", IssueCode.UNKNOWN_PROBLEM),
        ("space", IssueCode.UNKNOWN_SPACE),
        ("initial_design", IssueCode.UNKNOWN_INITIAL_DESIGN),
        ("optimizer", IssueCode.UNKNOWN_OPTIMIZER),
        ("strategy", IssueCode.UNKNOWN_STRATEGY),
    ],
)
def test_unknown_component_is_refused(
    tmp_path: Path, role: str, code: IssueCode
) -> None:
    with pytest.raises(ComponentError) as caught:
        build(tmp_path, **{role: {"name": "missing", "parameters": {}}})
    assert caught.value.code is code
