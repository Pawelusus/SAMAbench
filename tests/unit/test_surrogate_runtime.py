from dataclasses import replace
from typing import NoReturn

import numpy as np
import pytest

from samabench.core.surrogate import BaseSurrogate, SurrogateModel
from samabench.errors import ComponentError, ContractError
from samabench.managed import surrogate_runtime
from samabench.managed.surrogate_runtime import SurrogateRuntime
from tests.doubles import MeanICL, MeanSurrogate, ScoringSurrogate

X = np.array([[0.0], [1.0], [2.0]])
Y = np.array([1.0, 3.0, 5.0])


@pytest.mark.parametrize("model", [MeanSurrogate(), MeanICL()])
def test_fit_and_predict_reach_the_surrogate(model: SurrogateModel) -> None:
    runtime = SurrogateRuntime(model)
    runtime.fit(X, Y)
    assert runtime.predict(np.zeros((2, 1))).tolist() == [3, 3]


def test_labels_reach_the_surrogate_and_its_scores_come_back() -> None:
    model = ScoringSurrogate(good_share=0.4)
    runtime = SurrogateRuntime(model)
    good = np.array([True, False, False])
    runtime.fit_labels(X, good)
    assert model.fits[0][1] is good
    assert runtime.score(X).tolist() == [0, 1, 2]
    assert runtime.good_share == 0.4


@pytest.mark.parametrize("share", [0.0, 1.0, np.nan])
def test_share_of_good_measurements_lies_between_0_and_1(share: float) -> None:
    with pytest.raises(ValueError, match="greater than 0 and less than 1"):
        ScoringSurrogate(share)


def test_surrogate_has_to_be_of_one_of_the_two_kinds() -> None:
    class Neither(BaseSurrogate):
        metadata = MeanSurrogate().metadata
        settings = MeanSurrogate().settings

    with pytest.raises(ContractError, match="Neither has to be a SurrogateModel or"):
        SurrogateRuntime(Neither())


def test_only_a_surrogate_that_learns_in_context_has_a_context() -> None:
    conventional, in_context = (
        SurrogateRuntime(model) for model in (MeanSurrogate(), MeanICL())
    )
    for runtime in (conventional, in_context):
        runtime.fit(X, Y)
    assert (conventional.learns_in_context, conventional.context_size) == (False, 0)
    assert (in_context.learns_in_context, in_context.context_size) == (True, 3)


def test_calls_are_timed(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([10, 11, 20, 22, 30, 34, 40, 48])
    monkeypatch.setattr(surrogate_runtime, "perf_counter", lambda: next(clock))
    runtime = SurrogateRuntime(MeanSurrogate())
    assert [runtime.fit(X, Y), runtime.fit(X, Y)] == [1, 2]
    runtime.predict(X)
    runtime.predict(X)
    assert (runtime.seconds.fit, runtime.seconds.predict) == (3, 12)


@pytest.mark.parametrize("model", [MeanSurrogate(), MeanICL()])
def test_metadata_has_to_agree_with_the_base_class(
    model: SurrogateModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrong = replace(
        model.metadata,
        uses_in_context_learning=not model.metadata.uses_in_context_learning,
    )
    monkeypatch.setattr(type(model), "metadata", wrong)
    with pytest.raises(ContractError, match="in-context learning"):
        SurrogateRuntime(model)


@pytest.mark.parametrize(
    "model,message",
    [
        (MeanSurrogate(minimum=4), "at least 4 measurements, but gets 3"),
        (MeanICL(capacity=2), "at most 2 measurements, but gets 3"),
    ],
)
def test_wrong_number_of_measurements_is_refused(
    model: SurrogateModel, message: str
) -> None:
    with pytest.raises(ContractError, match=message):
        SurrogateRuntime(model).fit(X, Y)


@pytest.mark.parametrize(
    "features,values",
    [([[0.0], [np.nan]], [1.0, 2.0]), ([[0.0], [1.0]], [1.0, np.inf]), ([[0.0]], [])],
)
def test_invalid_training_data_is_refused(
    features: list[list[float]], values: list[float]
) -> None:
    model = MeanSurrogate()
    with pytest.raises(ContractError):
        SurrogateRuntime(model).fit(np.array(features), np.array(values))
    assert not model.fits


@pytest.mark.parametrize("returned", [[1.0], [1.0, np.nan, 2.0], "abc"])
def test_invalid_predictions_are_refused(
    returned: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(MeanSurrogate, "predict", lambda self, X: returned)
    with pytest.raises(ContractError, match="the surrogate's predictions"):
        SurrogateRuntime(MeanSurrogate()).predict(X)


@pytest.mark.parametrize("method", ["unusable_rows", "fit", "predict"])
def test_error_of_the_surrogate_is_a_component_error(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> NoReturn:
        raise RuntimeError("boom")

    monkeypatch.setattr(MeanSurrogate, method, fail)
    runtime = SurrogateRuntime(MeanSurrogate())
    with pytest.raises(ComponentError, match=f"the surrogate's {method} raised"):
        runtime.unusable_rows(X)
        runtime.fit(X, Y)
        runtime.predict(X)
