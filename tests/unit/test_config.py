import json
from pathlib import Path

import pytest

from samabench.app import run_from_config
from samabench.config.loader import load_config
from samabench.errors import ComponentError, ConfigurationError, IssueCode
from tests.helpers import config

DELETED = object()


def write_config(tmp_path: Path, place: str, value: object) -> Path:
    """Write a valid config with the value at ``place`` replaced or deleted."""
    path = tmp_path / "config.json"
    data = config(path, tmp_path / "out")
    *parents, key = place.split(".")
    section = data
    for parent in parents:
        section = section[parent]
    if value is DELETED:
        del section[key]
    else:
        section[key] = value
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize(
    "place,value,code",
    [
        ("experiment.seed", True, IssueCode.INVALID_SEED),
        ("experiment.seed", 1.0, IssueCode.INVALID_SEED),
        ("experiment.seed", -1, IssueCode.INVALID_SEED),
        ("experiment.evaluation_budget", True, IssueCode.INVALID_EVALUATION_BUDGET),
        ("experiment.evaluation_budget", 0, IssueCode.INVALID_EVALUATION_BUDGET),
        ("experiment.snapshot_interval", True, IssueCode.INVALID_SNAPSHOT_INTERVAL),
        ("experiment.snapshot_interval", 1.5, IssueCode.INVALID_SNAPSHOT_INTERVAL),
        ("experiment.snapshot_interval", "2", IssueCode.INVALID_SNAPSHOT_INTERVAL),
        ("experiment.snapshot_interval", 0, IssueCode.INVALID_SNAPSHOT_INTERVAL),
        ("experiment.snapshot_interval", -1, IssueCode.INVALID_SNAPSHOT_INTERVAL),
        ("experiment.output_dir", " ", IssueCode.INVALID_OUTPUT_CONFIGURATION),
        ("experiment.output_dir", 3, IssueCode.INVALID_OUTPUT_CONFIGURATION),
        ("space.parameters", [], IssueCode.INVALID_COMPONENT_PARAMETERS),
        ("strategy.parameters", [], IssueCode.INVALID_COMPONENT_PARAMETERS),
        ("initial_design.parameters", 1, IssueCode.INVALID_COMPONENT_PARAMETERS),
        ("problem.parameters", None, IssueCode.INVALID_COMPONENT_PARAMETERS),
        (
            "optimizer.parameters",
            {"batch_size": float("nan")},
            IssueCode.INVALID_COMPONENT_PARAMETERS,
        ),
        ("schema_version", True, IssueCode.INVALID_CONFIGURATION),
        ("schema_version", 2.0, IssueCode.INVALID_CONFIGURATION),
        ("schema_version", 1, IssueCode.INVALID_CONFIGURATION),
        ("experiment.name", " ", IssueCode.INVALID_CONFIGURATION),
        ("optimizer.name", "", IssueCode.INVALID_CONFIGURATION),
        # A missing or unknown key is never blamed on the value beside it.
        ("experiment.seed", DELETED, IssueCode.INVALID_CONFIGURATION),
        ("experiment.sed", 1, IssueCode.INVALID_CONFIGURATION),
        ("optimizer.parameters", DELETED, IssueCode.INVALID_CONFIGURATION),
        ("initial_design", DELETED, IssueCode.INVALID_CONFIGURATION),
        ("strategy", DELETED, IssueCode.INVALID_CONFIGURATION),
        ("optimizer.paramters", {}, IssueCode.INVALID_CONFIGURATION),
        ("archive_managment", {}, IssueCode.INVALID_CONFIGURATION),
    ],
)
def test_invalid_config_is_refused(
    tmp_path: Path, place: str, value: object, code: IssueCode
) -> None:
    with pytest.raises(ConfigurationError) as caught:
        load_config(write_config(tmp_path, place, value))
    assert caught.value.code is code
    assert place in str(caught.value)


def test_message_names_every_error(tmp_path: Path) -> None:
    path = write_config(tmp_path, "experiment.seed", -1)
    data = json.loads(path.read_text())
    data["experiment"]["evaluation_budget"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ConfigurationError) as caught:
        load_config(path)
    assert "experiment.seed" in str(caught.value)
    assert "experiment.evaluation_budget" in str(caught.value)


@pytest.mark.parametrize("content", [b'{"name": "\xff"}', b"{", b""])
def test_unreadable_file_is_a_configuration_error(
    tmp_path: Path, content: bytes
) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(content)
    with pytest.raises(ConfigurationError) as caught:
        load_config(path)
    assert caught.value.code is IssueCode.INVALID_CONFIGURATION


@pytest.mark.parametrize("value", [None, DELETED])
def test_space_can_be_left_out(tmp_path: Path, value: object) -> None:
    assert load_config(write_config(tmp_path, "space", value)).space is None


def test_null_interval_disables_snapshots(tmp_path: Path) -> None:
    path = write_config(tmp_path, "experiment.snapshot_interval", None)
    assert load_config(path).experiment.snapshot_interval is None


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
    path = write_config(tmp_path, "space.parameters", {"lower": lower, "upper": upper})
    with pytest.raises(ComponentError) as caught:
        run_from_config(path)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
