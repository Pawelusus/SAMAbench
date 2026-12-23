import json
from pathlib import Path

import pytest

from samabench.config.loader import load_config
from samabench.errors import ConfigurationError
from tests.helpers import config


@pytest.mark.parametrize("value", [-1, 1.5, True, "2"])
def test_bad_interval(tmp_path: Path, value: object) -> None:
    p = tmp_path / "c.json"
    d = config(p, tmp_path / "o")
    d["experiment"]["snapshot_interval"] = value
    p.write_text(json.dumps(d))
    with pytest.raises(ConfigurationError):
        load_config(p)


@pytest.mark.parametrize("value", [0, None])
def test_disable_interval(tmp_path: Path, value: int | None) -> None:
    p = tmp_path / "c.json"
    config(p, tmp_path / "o", interval=value)
    assert load_config(p).experiment.snapshot_interval is None


def test_bool_iterations_rejected(tmp_path: Path) -> None:
    p = tmp_path / "c.json"
    d = config(p, tmp_path / "o")
    d["experiment"]["iterations"] = True
    p.write_text(json.dumps(d))
    with pytest.raises(ConfigurationError):
        load_config(p)


@pytest.mark.parametrize(
    "lower,upper",
    [
        ([True, -1], [2, 1]),
        (["-1", -1], [2, 1]),
        ([-1, -1], [False, 1]),
        ([-1, -1], ["2", 1]),
    ],
)
def test_invalid_bound_types_rejected(
    tmp_path: Path, lower: list[object], upper: list[object]
) -> None:
    from samabench.app import run_from_config
    from samabench.errors import ComponentError, IssueCode

    path = tmp_path / "config.json"
    data = config(path, tmp_path / "out")
    data["space"]["parameters"] = {"lower": lower, "upper": upper}
    path.write_text(json.dumps(data))
    with pytest.raises(ComponentError) as caught:
        run_from_config(path)
    assert caught.value.code is IssueCode.INVALID_SEARCH_SPACE


def test_boolean_seed_has_seed_specific_code(tmp_path: Path) -> None:
    from samabench.errors import IssueCode

    path = tmp_path / "config.json"
    data = config(path, tmp_path / "out")
    data["experiment"]["seed"] = True
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigurationError) as caught:
        load_config(path)
    assert caught.value.code is IssueCode.INVALID_SEED
