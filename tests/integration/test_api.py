from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from samabench import run_experiment
from samabench.errors import ConfigurationError, IssueCode
from tests.helpers import config


@pytest.mark.parametrize("kind", [Path, str])
def test_file_and_dictionary_give_the_same_run(tmp_path: Path, kind: Any) -> None:
    config(tmp_path / "config.json", tmp_path / "file")
    data = config(tmp_path / "unused.json", tmp_path / "dictionary")
    from_file = run_experiment(kind(tmp_path / "config.json"))
    from_dictionary = run_experiment(data)
    assert from_dictionary.output_dir == str(tmp_path / "dictionary")
    assert replace(from_dictionary, output_dir=from_file.output_dir) == from_file
    assert (tmp_path / "file" / "evaluations.jsonl").read_bytes() == (
        tmp_path / "dictionary" / "evaluations.jsonl"
    ).read_bytes()


def test_dictionary_is_checked_like_a_file(tmp_path: Path) -> None:
    data = config(tmp_path / "config.json", tmp_path / "out")
    data["experiment"]["seed"] = True
    with pytest.raises(ConfigurationError) as caught:
        run_experiment(data)
    assert caught.value.code is IssueCode.INVALID_SEED


def test_dictionary_that_json_cannot_hold_is_refused(tmp_path: Path) -> None:
    data = config(tmp_path / "config.json", tmp_path / "out")
    data["experiment"]["output_dir"] = tmp_path / "out"
    with pytest.raises(ConfigurationError, match="as JSON: .*Path") as caught:
        run_experiment(data)
    assert caught.value.code is IssueCode.INVALID_CONFIGURATION
    assert not (tmp_path / "out").exists()
