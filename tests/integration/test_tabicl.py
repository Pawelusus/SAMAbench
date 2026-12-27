import hashlib
import socket
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from samabench import run_experiment
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import surrogates
from samabench.surrogates import tabicl as adapter
from tests.helpers import example
from tests.unit.contracts.checks import check_surrogate

WEIGHTS = b"the right weights"


class FakeHub:
    """Stands in for ``huggingface_hub`` and never uses the network."""

    def __init__(self, folder: Path) -> None:
        self.stored = folder / "stored"
        self.file = folder / "link"
        self.offered = WEIGHTS
        self.asked_for: list[tuple[str, ...]] = []

    def hf_hub_download(self, repo_id: str, filename: str, *, revision: str) -> str:
        self.asked_for.append((repo_id, filename, revision))
        self.stored.write_bytes(self.offered)
        self.file.symlink_to(self.stored)
        return str(self.file)


class FakeRegressor:
    """Stands in for ``TabICLRegressor`` and predicts the mean of its context."""

    def __init__(self, **options: object) -> None:
        self.options = options

    def fit(self, X: Any, y: Any) -> None:
        self.mean = y.mean()

    def predict(self, X: Any, output_type: str) -> Any:
        assert output_type == "mean"
        return np.full(len(X), self.mean, dtype=np.float32)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    """Replace TabICL, installed or not, and expect ``WEIGHTS`` as its weight file."""
    fake = FakeHub(tmp_path)
    modules: Any = sys.modules
    package = SimpleNamespace(TabICLRegressor=FakeRegressor)
    monkeypatch.setitem(modules, "tabicl", package)
    monkeypatch.setitem(modules, "huggingface_hub", fake)
    fingerprint = hashlib.sha256(WEIGHTS).hexdigest()
    monkeypatch.setattr(adapter, "WEIGHTS_SHA256", fingerprint)
    return fake


def create(seed: int = 1) -> Any:
    return surrogates.create("tabicl", {}, seed=seed)


def test_run_without_the_package_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "tabicl", None)
    with pytest.raises(ComponentError, match="install samabench") as caught:
        run_experiment(example("sphere_ga_ib_tabicl", tmp_path / "out"))
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY


def test_model_is_built_from_one_exact_weight_file(hub: FakeHub) -> None:
    surrogate = create(seed=7)
    surrogate.prepare()
    assert surrogate._regressor.options == {
        "model_path": hub.file,
        "allow_auto_download": False,
        "device": "cpu",
        "random_state": 7,
    }
    assert hub.asked_for == [
        (adapter.WEIGHTS_REPOSITORY, adapter.WEIGHTS_FILE, adapter.WEIGHTS_COMMIT)
    ]


def test_wrong_weight_file_is_refused_and_named(hub: FakeHub) -> None:
    hub.offered = b"other weights"
    with pytest.raises(ComponentError, match="not the expected weight file") as caught:
        adapter.ensure_weights()
    assert caught.value.code is IssueCode.COMPONENT_ERROR
    # Deleting the link alone would bring the same file back.
    assert str(hub.stored) in str(caught.value)


def test_measurements_become_the_context(hub: FakeHub) -> None:
    surrogate = create()
    surrogate.prepare()
    assert surrogate.context_size == 0
    surrogate.fit(np.zeros((3, 2)), np.array([1.0, 2.0, 6.0]))
    assert surrogate.context_size == 3
    predictions = surrogate.predict(np.zeros((4, 2)))
    assert predictions.tolist() == [3.0] * 4
    assert predictions.dtype == np.float64


def test_fit_before_the_preparation_is_refused(hub: FakeHub) -> None:
    with pytest.raises(RuntimeError, match="prepare"):
        create().fit(np.zeros((3, 2)), np.zeros(3))


@pytest.fixture
def real_tabicl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip a test without the real model, and let no test use the network."""
    pytest.importorskip("tabicl", reason="needs samabench[surrogates]")
    from huggingface_hub import try_to_load_from_cache

    if not try_to_load_from_cache(
        adapter.WEIGHTS_REPOSITORY,
        adapter.WEIGHTS_FILE,
        revision=adapter.WEIGHTS_COMMIT,
    ):
        pytest.skip("needs TabICL's weight file, see the README")

    def refuse(*args: object) -> None:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.mark.slow
def test_real_model_can_learn_and_predict(real_tabicl: None) -> None:
    check_surrogate("tabicl")
