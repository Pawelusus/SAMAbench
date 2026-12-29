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

RIGHT_BYTES = b"the right weights"


class FakeHub:
    """Stands in for ``huggingface_hub`` and never uses the network."""

    def __init__(self, folder: Path) -> None:
        self.stored = folder / "stored"
        self.file = folder / "link"
        self.offered = RIGHT_BYTES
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

    def get_params(self, deep: bool) -> dict[str, object]:
        return self.options

    def fit(self, X: Any, y: Any) -> None:
        self.mean = y.mean()

    def predict(self, X: Any, output_type: str) -> Any:
        assert output_type == "mean"
        return np.full(len(X), self.mean, dtype=np.float32)


class FakeClassifier(FakeRegressor):
    """Stands in for ``TabICLClassifier`` and predicts the share of good ones."""

    def predict_proba(self, X: Any) -> Any:
        return np.full((len(X), 2), [1 - self.mean, self.mean], dtype=np.float32)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    """Replace TabICL, installed or not, and expect ``RIGHT_BYTES`` in its files."""
    fake = FakeHub(tmp_path)
    modules: Any = sys.modules
    package = SimpleNamespace(
        TabICLRegressor=FakeRegressor, TabICLClassifier=FakeClassifier
    )
    monkeypatch.setitem(modules, "tabicl", package)
    monkeypatch.setitem(modules, "huggingface_hub", fake)
    fingerprint = hashlib.sha256(RIGHT_BYTES).hexdigest()
    for task, (file, _) in list(adapter.WEIGHTS.items()):
        monkeypatch.setitem(adapter.WEIGHTS, task, (file, fingerprint))
    return fake


def create(name: str = "tabicl", seed: int = 1, **parameters: object) -> Any:
    if name == "tabicl_classifier":
        parameters["good_share"] = 0.3
    return surrogates.create(name, parameters, seed=seed)


def test_run_without_the_package_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "tabicl", None)
    with pytest.raises(ComponentError, match="install samabench") as caught:
        run_experiment(example("sphere_ga_ib_tabicl", tmp_path / "out"))
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY


def test_classifier_needs_the_package_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tabicl", None)
    with pytest.raises(ComponentError, match="install samabench"):
        create("tabicl_classifier")


@pytest.mark.parametrize(
    "name,attribute,file",
    [
        ("tabicl", "_regressor", "tabicl-regressor-v2-20260212.ckpt"),
        ("tabicl_classifier", "_classifier", "tabicl-classifier-v2-20260212.ckpt"),
    ],
)
def test_model_is_built_from_one_exact_weight_file(
    hub: FakeHub, name: str, attribute: str, file: str
) -> None:
    chosen: dict[str, object] = {
        "n_estimators": 2,
        "norm_methods": ["robust"],
        "feat_shuffle_method": "random",
        "outlier_threshold": 3.0,
    }
    if name == "tabicl_classifier":
        chosen["class_shuffle_method"] = "none"
        chosen["softmax_temperature"] = 0.5
        chosen["average_logits"] = False
    surrogate = create(name, seed=7, **chosen)
    surrogate.prepare()
    fixed = {"allow_auto_download": False, "device": "cpu", "random_state": 7}
    settings = {**chosen, **fixed}
    assert surrogate.settings == settings
    options = getattr(surrogate, attribute).options
    assert options == {**settings, "model_path": hub.file}
    assert hub.asked_for == [(adapter.WEIGHTS_REPOSITORY, file, adapter.WEIGHTS_COMMIT)]
    metadata = surrogate.metadata
    assert (metadata.family, metadata.model_id) == (name, file)
    assert metadata.revision == hashlib.sha256(RIGHT_BYTES).hexdigest()


@pytest.mark.parametrize(
    "name,value",
    [("n_estimators", 0), ("norm_methods", []), ("outlier_threshold", 0)],
)
def test_value_outside_its_range_is_refused(
    hub: FakeHub, name: str, value: object
) -> None:
    chosen: dict[str, Any] = {name: value}
    with pytest.raises(ComponentError, match=f"{name}.*should"):
        create(**chosen)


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


def test_score_is_the_probability_of_being_good(hub: FakeHub) -> None:
    surrogate = create("tabicl_classifier")
    surrogate.prepare()
    surrogate.fit(np.zeros((4, 2)), np.array([True, False, False, False]))
    assert surrogate.context_size == 4
    scores = surrogate.score(np.zeros((3, 2)))
    assert scores.tolist() == [0.25] * 3
    assert scores.dtype == np.float64


@pytest.mark.parametrize("name", ["tabicl", "tabicl_classifier"])
def test_fit_before_the_preparation_is_refused(hub: FakeHub, name: str) -> None:
    with pytest.raises(RuntimeError, match="prepare"):
        create(name).fit(np.zeros((3, 2)), np.zeros(3))


@pytest.fixture
def real_tabicl(task: adapter.Task, monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip a test without the real model, and let no test use the network."""
    pytest.importorskip("tabicl", reason="needs samabench[surrogates]")
    from huggingface_hub import try_to_load_from_cache

    if not try_to_load_from_cache(
        adapter.WEIGHTS_REPOSITORY,
        adapter.WEIGHTS[task][0],
        revision=adapter.WEIGHTS_COMMIT,
    ):
        pytest.skip("needs TabICL's weight file, see the README")

    def refuse(*args: object) -> None:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,task", [("tabicl", "regressor"), ("tabicl_classifier", "classifier")]
)
def test_real_model_can_learn_and_predict(name: str, real_tabicl: None) -> None:
    check_surrogate(name)
