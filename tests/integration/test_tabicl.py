import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from samabench.registry.builtins import surrogates
from samabench.surrogates import tabicl as adapter


class FakeHub:
    """Stands in for ``huggingface_hub`` and never uses the network."""

    def __init__(self, folder: Path) -> None:
        self.file = folder / "weights"
        self.asked_for: list[tuple[str, ...]] = []

    def hf_hub_download(self, repo_id: str, filename: str, *, revision: str) -> str:
        self.asked_for.append((repo_id, filename, revision))
        self.file.write_bytes(b"the right weights")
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
    """Replace TabICL and the download of its weights, installed or not."""
    fake = FakeHub(tmp_path)
    modules: Any = sys.modules
    package = SimpleNamespace(TabICLRegressor=FakeRegressor)
    monkeypatch.setitem(modules, "tabicl", package)
    monkeypatch.setitem(modules, "huggingface_hub", fake)
    return fake


def create(seed: int = 1) -> Any:
    return surrogates.create("tabicl", {}, seed=seed)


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
