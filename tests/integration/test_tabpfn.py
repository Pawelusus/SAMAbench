import dataclasses
import hashlib
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from samabench import run_experiment
from samabench.config.model import parse_config
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import surrogates
from samabench.runner.build import build_components
from samabench.surrogates import tabpfn as adapter
from tests.helpers import example
from tests.unit.contracts.checks import check_surrogate

RIGHT_BYTES = b"the right weights"


class FakeModelLoading:
    """Stands in for ``tabpfn.model_loading`` and never uses the network."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.file = folder / adapter.WEIGHTS["fast"].file
        self.offered: bytes | None = RIGHT_BYTES
        self.downloads: list[dict[str, object]] = []

    def get_cache_dir(self) -> Path:
        return self.folder

    def download_model(self, to: Path, **options: object) -> object:
        self.downloads.append(options)
        if self.offered is None:
            return [OSError("no connection")]
        to.write_bytes(self.offered)
        return "ok"


class FakeRegressor:
    """Stands in for ``TabPFNRegressor`` and predicts the mean of its context."""

    def __init__(self, options: dict[str, object]) -> None:
        self.options = options

    @classmethod
    def create_default_for_version(cls, version: object, **options: object) -> Any:
        return cls({"version": version, **options})

    def fit(self, X: Any, y: Any) -> None:
        self.mean = y.mean()

    def predict(self, X: Any, output_type: str) -> Any:
        assert output_type == "mean"
        return np.full(len(X), self.mean, dtype=np.float32)


@pytest.fixture
def loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeModelLoading:
    """Replace TabPFN, installed or not, and expect ``RIGHT_BYTES`` in its files."""
    fake = FakeModelLoading(tmp_path)
    modules: Any = sys.modules
    versions = SimpleNamespace(ModelVersion=str)
    package = SimpleNamespace(TabPFNRegressor=FakeRegressor)
    monkeypatch.setitem(modules, "tabpfn", package)
    monkeypatch.setitem(modules, "tabpfn.constants", versions)
    monkeypatch.setitem(modules, "tabpfn.model_loading", fake)
    fingerprint = hashlib.sha256(RIGHT_BYTES).hexdigest()
    for name, weights in adapter.WEIGHTS.items():
        expected = dataclasses.replace(weights, sha256=fingerprint)
        monkeypatch.setitem(adapter.WEIGHTS, name, expected)
    return fake


def create(seed: int = 1, **parameters: object) -> Any:
    return surrogates.create("tabpfn", parameters, seed=seed)


def test_run_without_the_package_ends_before_any_file_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "tabpfn", None)
    with pytest.raises(ComponentError, match="install samabench") as caught:
        run_experiment(example("sphere_ga_ib_tabpfn", tmp_path / "out"))
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY
    assert not (tmp_path / "out").exists()


def test_run_gives_the_model_its_own_seed(
    tmp_path: Path, loading: FakeModelLoading
) -> None:
    config = parse_config(json.dumps(example("sphere_ga_ib_tabpfn", tmp_path)))
    parts = build_components(config)
    assert parts.surrogate is not None
    model: Any = parts.surrogate.model
    model.prepare()
    assert model._regressor.options["random_state"] == parts.streams["surrogate"].seed


def test_weight_file_that_is_there_is_not_downloaded(loading: FakeModelLoading) -> None:
    loading.file.write_bytes(RIGHT_BYTES)
    assert adapter.ensure_weights() == loading.file
    assert loading.downloads == []


def test_missing_weight_file_is_downloaded_once(loading: FakeModelLoading) -> None:
    assert adapter.ensure_weights() == loading.file
    assert adapter.ensure_weights() == loading.file
    assert loading.downloads == [
        {"version": "v3.5-fast", "which": "regressor", "model_name": loading.file.name}
    ]


def test_failed_download_says_what_to_do(loading: FakeModelLoading) -> None:
    loading.offered = None
    with pytest.raises(ComponentError, match="no connection") as caught:
        adapter.ensure_weights()
    assert caught.value.code is IssueCode.COMPONENT_ERROR
    assert "TABPFN_TOKEN" in str(caught.value)
    assert str(loading.file) in str(caught.value)


@pytest.mark.parametrize("is_there", [True, False])
def test_wrong_weight_file_is_refused(
    loading: FakeModelLoading, is_there: bool
) -> None:
    loading.offered = b"other weights"
    if is_there:
        loading.file.write_bytes(b"other weights")
    with pytest.raises(ComponentError, match="not the expected weight file") as caught:
        adapter.ensure_weights()
    assert caught.value.code is IssueCode.COMPONENT_ERROR


@pytest.mark.parametrize(
    ("parameters", "file", "version"),
    [
        ({}, "tabpfn-v3.5-fast-20260909.safetensors", "v3.5-fast"),
        ({"model": "normal"}, "tabpfn-v3.5-20260909.safetensors", "v3.5"),
    ],
)
def test_model_is_built_from_the_chosen_file(
    loading: FakeModelLoading, parameters: dict[str, object], file: str, version: str
) -> None:
    surrogate = create(seed=7, **parameters)
    surrogate.prepare()
    assert surrogate._regressor.options == {
        "version": version,
        "model_path": loading.folder / file,
        "device": "cpu",
        "random_state": 7,
    }
    assert [options["version"] for options in loading.downloads] == [version]
    assert surrogate.metadata.model_id == file
    assert surrogate.metadata.revision == hashlib.sha256(RIGHT_BYTES).hexdigest()


def test_measurements_become_the_context(loading: FakeModelLoading) -> None:
    surrogate = create()
    surrogate.prepare()
    assert surrogate.context_size == 0
    surrogate.fit(np.zeros((3, 2)), np.array([1.0, 2.0, 6.0]))
    assert surrogate.context_size == 3
    predictions = surrogate.predict(np.zeros((4, 2)))
    assert predictions.tolist() == [3.0] * 4
    assert predictions.dtype == np.float64


def test_fit_before_the_preparation_is_refused(loading: FakeModelLoading) -> None:
    with pytest.raises(RuntimeError, match="prepare"):
        create().fit(np.zeros((3, 2)), np.zeros(3))


@pytest.fixture
def real_tabpfn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip a test without the real model, and let no test use the network."""
    pytest.importorskip("tabpfn", reason="needs samabench[surrogates]")
    from tabpfn.model_loading import get_cache_dir

    if not (Path(get_cache_dir()) / adapter.WEIGHTS["fast"].file).exists():
        pytest.skip("needs TabPFN's weight file, see the README")

    def refuse(*args: object) -> None:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.mark.slow
def test_real_model_can_learn_and_predict(real_tabpfn: None) -> None:
    check_surrogate("tabpfn")
