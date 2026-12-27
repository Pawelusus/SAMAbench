from typing import Any

import numpy as np
import pytest

from samabench.core.arrays import FloatMatrix
from samabench.core.constants import FeatureNormalization, TargetNormalization
from samabench.core.search_space import SearchSpace
from samabench.core.surrogate import SurrogateModel
from samabench.errors import ComponentError
from samabench.managed.normalization import Normalization
from samabench.registry.builtins import surrogates
from samabench.spaces.continuous_space import ContinuousSpace

SQUARE = ContinuousSpace([0.0, 0.0], [1.0, 1.0])
MEASURED = np.random.default_rng(1).random((12, 2))
VALUES = np.sin(5 * MEASURED[:, 0]) + MEASURED[:, 1] ** 2
OTHERS = np.random.default_rng(2).random((30, 2))
FLAT = "rows lie in a lower-dimensional subspace"


def rbf(space: SearchSpace = SQUARE, **parameters: Any) -> SurrogateModel:
    return surrogates.create("rbf", parameters, space=space)


def test_measured_values_are_reproduced() -> None:
    model = rbf()
    model.fit(MEASURED, VALUES)
    assert np.allclose(model.predict(MEASURED), VALUES)


def test_smoothing_allows_a_distance_to_the_measured_values() -> None:
    model = rbf(smoothing=1.0)
    model.fit(MEASURED, VALUES)
    assert np.abs(model.predict(MEASURED) - VALUES).max() > 0.01


def test_negative_smoothing_is_refused() -> None:
    with pytest.raises(ComponentError, match="smoothing must be at least 0"):
        rbf(smoothing=-0.1)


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
    assert np.allclose(model.predict(X), X[:, 0])


def test_scaling_the_values_does_not_change_the_predictions() -> None:
    plain, scaled = rbf(), rbf()
    plain.fit(MEASURED, VALUES)
    scale = Normalization(
        FeatureNormalization.IDENTITY, TargetNormalization.STANDARD
    ).fitness_scale(VALUES)
    scaled.fit(MEASURED, scale.scale(VALUES))
    restored = scale.restore(scaled.predict(OTHERS))
    assert np.allclose(restored, plain.predict(OTHERS))


def test_minimum_depends_on_the_features_and_not_on_the_variables() -> None:
    class ThreeFeatures(ContinuousSpace):
        """Describes its only variable by three numbers."""

        def to_features(self, X: FloatMatrix) -> FloatMatrix:
            return np.hstack([X, X**2, X**3])

    assert rbf().minimum_training_samples == 3
    assert rbf(ThreeFeatures([0.0], [1.0])).minimum_training_samples == 4


def test_prediction_before_the_first_fit_is_refused() -> None:
    with pytest.raises(RuntimeError, match="not been fitted"):
        rbf().predict(OTHERS)
