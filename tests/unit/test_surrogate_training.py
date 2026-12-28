from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from samabench.core.archive_management import TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.core.constants import (
    FeatureNormalization,
    SurrogateUpdateMode,
    SurrogateUpdateReason,
    TargetNormalization,
)
from samabench.core.records import SurrogateUpdateRecord
from samabench.core.run_writer import SurrogateFits
from samabench.core.surrogate import BaseSurrogate
from samabench.core.training import UpdateDecision
from samabench.errors import ComponentError, ContractError
from samabench.managed.normalization import Normalization
from samabench.managed.surrogate_runtime import SurrogateRuntime
from samabench.managed.training_controller import SurrogateTrainingController
from samabench.registry.builtins import (
    archive_managements,
    spaces,
    training_strategies,
)
from tests.doubles import MeanICL, MeanSurrogate, RefusingSurrogate, ScoringSurrogate

NOTHING = Normalization(FeatureNormalization.IDENTITY, TargetNormalization.IDENTITY)
BOTH = Normalization(FeatureNormalization.UNIT_CUBE, TargetNormalization.STANDARD)
CANDIDATES = np.array([[50.0]])


def controller(
    model: BaseSurrogate,
    training: Any = "every_iteration",
    selection: Any = "all_measurements",
    normalization: Normalization = NOTHING,
    **parameters: Any,
) -> SurrogateTrainingController:
    """Build a controller; a component can be given or named.

    The parameters go to the component that is not the default one.
    """
    if isinstance(training, str):
        settings = {} if training == "every_iteration" else parameters
        training = training_strategies.create(training, settings)
    if isinstance(selection, str):
        settings = {} if selection == "all_measurements" else parameters
        selection = archive_managements.create(selection, settings)
    return SurrogateTrainingController(
        runtime=SurrogateRuntime(model),
        training_strategy=training,
        archive_management=selection,
        space=spaces.create("continuous_space", {"lower": [0], "upper": [100]}),
        normalization=normalization,
        evaluation_budget=50,
    )


def view(count: int) -> ArchiveView:
    """Measure the candidates 1, 2, 3 and so on, with the fitness 10, 20, 30."""
    values = np.arange(1.0, count + 1)
    return ArchiveView(values[:, None], 10 * values, np.arange(1, count + 1))


def fit(
    control: SurrogateTrainingController, count: int, completed: int = 1
) -> SurrogateUpdateRecord:
    """Let a controller update after this many measurements, and expect a fit."""
    record = control.update_if_due(view(count), completed, CANDIDATES)
    assert record is not None
    return record


def test_every_fit_is_recorded() -> None:
    control = controller(MeanSurrogate())
    first, second = fit(control, 3, completed=1), fit(control, 5, completed=2)
    assert first.fit_seconds is not None and second.fit_seconds is not None
    assert replace(first, data_hash="", fit_seconds=None) == SurrogateUpdateRecord(
        update_index=0,
        iteration=2,
        completed_iterations=1,
        objective_evaluations=3,
        mode=SurrogateUpdateMode.INITIAL_FIT,
        reason=SurrogateUpdateReason.INITIALIZATION,
        skip_cause=None,
        selected_rows=3,
        evaluation_ids=(1, 2, 3),
        data_hash="",
        features="identity",
        targets={"kind": "identity", "mean": None, "std": None},
        fit_seconds=None,
    )
    assert (second.update_index, second.mode, second.reason) == (
        1,
        "refit",
        "every_iteration",
    )
    total = first.fit_seconds + second.fit_seconds
    assert control.surrogate_seconds.fit == pytest.approx(total)


@pytest.mark.parametrize(
    "training,parameters,expected",
    [
        ("every_iteration", {}, [1, 2, 3, 4, 5, 6, 7, 8]),
        ("periodic_evaluations", {"every": 4}, [1, 3, 5, 7]),
        ("periodic_iterations", {"every": 3}, [1, 4, 7]),
    ],
)
def test_training_strategy_sets_the_schedule(
    training: str, parameters: dict[str, Any], expected: list[int]
) -> None:
    """Every iteration completes with two new measurements."""
    control = controller(MeanSurrogate(), training, **parameters)
    fitted = [
        completed
        for completed in range(1, 9)
        if control.update_if_due(view(2 * completed), completed, CANDIDATES)
    ]
    assert fitted == expected


def test_surrogate_that_learns_in_context_gets_its_own_modes() -> None:
    control = controller(MeanICL(capacity=2), selection="most_recent", max_size=2)
    records = [fit(control, 3), fit(control, 4)]
    assert [record.mode for record in records] == ["context_install", "context_replace"]
    assert [record.evaluation_ids for record in records] == [(2, 3), (3, 4)]


def test_archive_management_sees_the_candidates_to_predict() -> None:
    control = controller(MeanSurrogate(), selection="nearest_to_candidates", max_size=1)
    record = control.update_if_due(view(9), 1, np.array([[4.2]]))
    assert record is not None
    assert record.evaluation_ids == (4,)


def test_surrogate_works_on_the_scaled_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MeanSurrogate, "predict", lambda self, X: X[:, 0])
    model = MeanSurrogate()
    control = controller(model, normalization=BOTH)
    record = fit(control, 3)
    std = np.std([10, 20, 30])
    features, values = model.fits[0]
    assert features[:, 0].tolist() == [0.01, 0.02, 0.03]
    assert values == pytest.approx([-10 / std, 0, 10 / std])
    assert record.features == "unit_cube"
    assert record.targets == {"kind": "standard", "mean": 20, "std": std}
    # The candidate 50 is seen as 0.5, and 0.5 is the prediction to scale back.
    assert control.predict(CANDIDATES) == pytest.approx([0.5 * std + 20])


def test_classification_surrogate_learns_which_measurements_are_good() -> None:
    model = ScoringSurrogate(good_share=0.4)
    control = controller(model, selection="most_recent", max_size=5)
    fitness = np.array([1.0, 1.0, 5.0, 3.0, 9.0, 8.0, 4.0])
    measured = ArchiveView(np.arange(7.0)[:, None], fitness, np.arange(1, 8))
    record = control.update_if_due(measured, 1, CANDIDATES)
    assert record is not None
    rows, good = model.fits[0]
    assert rows[good][:, 0].tolist() == [3, 6]
    assert rows[~good][:, 0].tolist() == [2, 4, 5]
    assert record.targets == {"kind": "identity", "mean": None, "std": None}
    assert control.predicts_scores
    assert control.predict(CANDIDATES).tolist() == [50]


def test_classification_surrogate_cannot_learn_from_equal_fitness() -> None:
    control = controller(ScoringSurrogate())
    equal = ArchiveView(np.array([[1.0], [2.0]]), np.ones(2), np.array([1, 2]))
    message = "first fit impossible: all selected measurements have the same fitness"
    with pytest.raises(ComponentError, match=message):
        control.update_if_due(equal, 1, CANDIDATES)


def test_scaling_stays_the_same_until_the_next_fit() -> None:
    control = controller(
        MeanSurrogate(), "periodic_evaluations", normalization=BOTH, every=10
    )
    fit(control, 3)
    assert control.update_if_due(view(5), 2, CANDIDATES) is None
    assert control.predict(CANDIDATES) == pytest.approx([20])


def test_skipped_fit_is_recorded_and_keeps_the_previous_model() -> None:
    model = RefusingSurrogate({2})
    control = controller(model, normalization=BOTH)
    fit(control, 3)
    before = control.predict(CANDIDATES)
    message = "iteration 6: surrogate not refitted, .* rows on a line"
    with pytest.warns(UserWarning, match=message):
        skipped = fit(control, 9, completed=5)
    assert model.offered[1][:, 0].tolist() == pytest.approx(np.arange(1, 10) / 100)
    assert len(model.fits) == 1
    assert control.predict(CANDIDATES) == before == pytest.approx([20])
    fitted = fit(controller(MeanSurrogate(), normalization=BOTH), 9, completed=5)
    assert skipped == replace(
        fitted,
        update_index=None,
        mode=SurrogateUpdateMode.SKIPPED,
        reason=SurrogateUpdateReason.EVERY_ITERATION,
        skip_cause="rows on a line",
        targets=None,
        fit_seconds=None,
    )


@pytest.mark.filterwarnings("ignore:.*surrogate not refitted")
def test_skipped_fits_are_counted() -> None:
    control = controller(RefusingSurrogate({2, 4, 5, 7}))
    records = [fit(control, count) for count in range(1, 9)]
    indexes = [record.update_index for record in records]
    assert indexes == [0, None, 1, None, None, 2, None, 3]
    assert control.surrogate_fits == SurrogateFits(4, 4, 2)


@pytest.mark.filterwarnings("ignore:.*surrogate not refitted")
@pytest.mark.parametrize(
    "training,every", [("periodic_evaluations", 6), ("periodic_iterations", 3)]
)
def test_skipped_fit_is_tried_again_in_the_next_iteration(
    training: str, every: int
) -> None:
    """Every iteration completes with two new measurements."""
    control = controller(RefusingSurrogate({2, 3}), training, every=every)
    modes = {}
    for completed in range(1, 10):
        record = control.update_if_due(view(2 * completed), completed, CANDIDATES)
        if record is not None:
            modes[completed] = str(record.mode)
    assert modes == {
        1: "initial_fit",
        4: "skipped",
        5: "skipped",
        6: "refit",
        9: "refit",
    }


def test_first_fit_cannot_be_skipped() -> None:
    with pytest.raises(ComponentError, match="first fit impossible: rows on a line"):
        fit(controller(RefusingSurrogate({1})), 3)


def test_hash_identifies_the_measurements() -> None:
    measured = view(3)
    hashes = []
    for data in (
        measured,
        view(3),
        replace(measured, X=measured.X + 1),
        replace(measured, fitness=measured.fitness + 1),
        replace(measured, evaluation_ids=measured.evaluation_ids + 1),
    ):
        record = controller(MeanSurrogate()).update_if_due(data, 1, CANDIDATES)
        assert record is not None
        hashes.append(record.data_hash)
    assert hashes[0] == hashes[1]
    assert len(set(hashes)) == 4
    assert hashes[0].startswith("sha256:") and len(hashes[0]) == 7 + 64


class Stub:
    """Training strategy and archive management that give fixed answers."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer

    def decide(self, state: object) -> Any:
        return self.answer

    def maximum_rows(self, budget: int) -> int:
        return budget

    def select(self, view: ArchiveView, **others: object) -> Any:
        return self.answer


ONE_ROW = TrainingData(np.zeros((1, 1)), np.zeros(1), np.array([1]))


@pytest.mark.parametrize(
    "components,error,message",
    [
        ({"training": Stub(UpdateDecision(False))}, ContractError, "first fit"),
        ({"training": Stub(None)}, ComponentError, "the training strategy raised"),
        ({"selection": Stub(ONE_ROW)}, ContractError, "1 measurements instead of 3"),
        ({"selection": Stub(None)}, ComponentError, "archive management raised"),
    ],
)
def test_invalid_answers_of_components_are_refused(
    components: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        fit(controller(MeanSurrogate(), **components), 3)


def test_prediction_before_the_first_fit_is_refused() -> None:
    with pytest.raises(ContractError, match="before its first fit"):
        controller(MeanSurrogate()).predict(CANDIDATES)
