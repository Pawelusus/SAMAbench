from typing import Any

import numpy as np
import pytest

from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.core.surrogate import SurrogateModel
from samabench.errors import ComponentError
from samabench.registry.builtins import surrogates
from samabench.spaces.continuous_space import ContinuousSpace

SQUARE = ContinuousSpace([0.0, 0.0], [1.0, 1.0])
MEASURED = np.random.default_rng(1).random((12, 2))
VALUES = np.sin(5 * MEASURED[:, 0]) + MEASURED[:, 1] ** 2
OTHERS = np.random.default_rng(2).random((30, 2))
FLAT = "rows lie in a lower-dimensional subspace"


def rbf(space: SearchSpace = SQUARE, **parameters: Any) -> SurrogateModel:
    model = surrogates.create("rbf", parameters, space=space)
    assert isinstance(model, SurrogateModel)
    return model


def test_measured_values_are_reproduced() -> None:
    model = rbf()
    model.fit(MEASURED, VALUES)
    assert np.allclose(model.predict(MEASURED), VALUES)


def test_smoothing_allows_a_distance_to_the_measured_values() -> None:
    model = rbf(smoothing=1.0)
    model.fit(MEASURED, VALUES)
    assert np.abs(model.predict(MEASURED) - VALUES).max() > 0.01


@pytest.mark.parametrize(
    "chosen,degree",
    [
        ({"kernel": "linear"}, 0),
        ({"kernel": "thin_plate_spline"}, 1),
        ({"kernel": "cubic"}, 1),
        ({"kernel": "quintic"}, 2),
        ({"kernel": "gaussian", "epsilon": 3.0}, 0),
        ({"kernel": "linear", "epsilon": 2.0, "degree": 1, "smoothing": 0.5}, 1),
        ({"kernel": "cubic", "neighbors": 3}, 1),
    ],
)
def test_chosen_values_reach_the_model(chosen: dict[str, Any], degree: int) -> None:
    model = rbf(**chosen)
    assert model.metadata.model_id == chosen["kernel"]
    defaults = {"epsilon": 1.0, "neighbors": None, "smoothing": 0.0}
    assert model.settings == {**defaults, **chosen, "degree": degree}


@pytest.mark.parametrize(
    "parameters,message",
    [
        ({"smoothing": -0.1}, "smoothing.*should be"),
        ({"kernel": "gaussian", "epsilon": 0}, "epsilon.*should be"),
        ({"kernel": "gaussian"}, "needs epsilon"),
        ({"degree": 0}, "degree must be at least 1 with the kernel cubic"),
        ({"kernel": "linear", "degree": -1}, "degree must be at least 0"),
        ({"neighbors": 2}, "neighbors must be at least 3 with 2 variables"),
    ],
)
def test_values_that_do_not_work_are_refused(
    parameters: dict[str, Any], message: str
) -> None:
    with pytest.raises(ComponentError, match=message):
        rbf(**parameters)


def test_only_the_first_of_equal_rows_is_used() -> None:
    model, expected = rbf(), rbf()
    model.fit(np.vstack([MEASURED, MEASURED[:3]]), np.append(VALUES, [7.0, 8.0, 9.0]))
    expected.fit(MEASURED, VALUES)
    assert np.array_equal(model.predict(OTHERS), expected.predict(OTHERS))


@pytest.mark.parametrize(
    "rows,reason",
    [
        ([[0, 0], [1, 0], [1, 0]], "too few distinct rows"),
        # On a line.
        ([[0, 0], [0.5, 0.5], [1, 1]], FLAT),
        # On one face of the search space.
        ([[0, 1], [0.2, 1], [0.7, 1], [1, 1]], FLAT),
        # On a line, and the second variable has nearly converged.
        ([[0, 0], [0.5, 5e-10], [1, 1e-9]], FLAT),
        # Almost on a line. SciPy would accept these rows.
        ([[0, 0], [0.2, 0.2], [0.5, 0.5 + 1e-10], [1, 1]], FLAT),
        # The first two are so close that SciPy's equations for them are the same.
        ([[0, 0], [0, 1e-200], [1, 0], [0, 1]], "the RBF system is singular"),
    ],
)
def test_reason_is_given_for_rows_that_cannot_be_used(
    rows: list[list[float]], reason: str
) -> None:
    assert rbf().unusable_rows(np.array(rows, dtype=np.float64)) == reason


@pytest.mark.parametrize(
    "rows",
    [
        [[0, 0], [1, 0], [0, 1]],
        [[0, 0], [1, 0], [0, 1], [1, 0], [0, 0]],
        # The second variable has nearly converged, but the rows are not on a line.
        [[0, 0], [0.5, 1e-9], [1, 0]],
    ],
)
def test_rows_that_spread_in_every_direction_can_be_used(
    rows: list[list[float]],
) -> None:
    X = np.array(rows, dtype=np.float64)
    model = rbf()
    assert model.unusable_rows(X) is None
    model.fit(X, X[:, 0])


def test_minimum_depends_on_the_features_and_not_on_the_variables() -> None:
    class ThreeFeatures(ContinuousSpace):
        """Describes its only variable by three numbers."""

        def to_features(self, X: FloatMatrix) -> FloatMatrix:
            return np.hstack([X, X**2, X**3])

    assert rbf().minimum_training_samples == 3
    assert rbf(ThreeFeatures([0.0], [1.0])).minimum_training_samples == 4


def test_rows_have_to_determine_the_polynomial() -> None:
    constant, quadratic = rbf(degree=0, kernel="linear"), rbf(degree=2)
    assert constant.minimum_training_samples == 2
    # 1, x, y, x*x, x*y and y*y.
    assert quadratic.minimum_training_samples == 6
    angles = np.linspace(0, 6, 12)
    circle = 0.5 + 0.4 * np.column_stack([np.cos(angles), np.sin(angles)])
    assert rbf().unusable_rows(circle) is None
    reason = "rows do not determine the polynomial"
    assert quadratic.unusable_rows(circle) == reason
    assert quadratic.unusable_rows(MEASURED) is None
    quadratic.fit(MEASURED, VALUES)
    on_a_line = np.array([[0.1, 0.1], [0.4, 0.4]])
    assert constant.unusable_rows(on_a_line) is None
    constant.fit(on_a_line, np.array([1.0, 2.0]))


def test_prediction_before_the_first_fit_is_refused() -> None:
    with pytest.raises(RuntimeError, match="not been fitted"):
        rbf().predict(OTHERS)
