import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor

from samabench.errors import ComponentError
from samabench.registry.builtins import surrogates

MEASURED = np.random.default_rng(1).random((12, 2))
# With these values, one length ends at the lower limit and the other at the upper one.
VALUES = 100 + np.sin(8 * MEASURED[:, 0])


def kriging(**parameters: object) -> Any:
    return surrogates.create("kriging", parameters, seed=7)


@pytest.mark.parametrize(
    "kernel,shape",
    [
        ("matern_1_2", {"name": "Matern", "nu": 0.5}),
        ("matern_3_2", {"name": "Matern", "nu": 1.5}),
        ("matern_5_2", {"name": "Matern", "nu": 2.5}),
        ("squared_exponential", {"name": "RBF"}),
    ],
)
def test_chosen_values_reach_the_model(kernel: str, shape: dict[str, object]) -> None:
    limits = {"minimum_length": 2, "maximum_length": 5}
    model = kriging(kernel=kernel, **limits, smoothing=0.1, restarts=3)
    assert model.metadata.model_id == kernel
    chosen = {"alpha": 0.1, "n_restarts_optimizer": 3, "random_state": 7}
    assert model.settings.items() >= chosen.items()
    # The search has to start between the limits.
    lengths = {"length_scale": 2.0, "length_scale_bounds": (2.0, 5.0)}
    assert model.settings["kernel"] == {**shape, **lengths}


@pytest.mark.parametrize(
    "parameters,message",
    [
        ({"minimum_length": 0}, "greater than 0"),
        ({"minimum_length": 5, "maximum_length": 5}, "less than maximum_length"),
        ({"smoothing": 0}, "at least 1e-10"),
    ],
)
def test_value_outside_its_range_is_refused(
    parameters: dict[str, object], message: str
) -> None:
    with pytest.raises(ComponentError, match=message):
        kriging(**parameters)


def test_measured_values_of_the_last_fit_are_reproduced() -> None:
    model = kriging()
    model.fit(MEASURED, -VALUES)
    model.fit(MEASURED, VALUES)
    assert np.allclose(model.predict(MEASURED), VALUES)


def test_prediction_far_from_all_measurements_is_their_mean() -> None:
    model = kriging()
    model.fit(MEASURED, VALUES)
    assert np.allclose(model.predict(np.full((1, 2), 1e6)), VALUES.mean())


def test_only_a_length_at_its_limit_is_no_reason_to_warn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(self: object, *args: object) -> None:
        warnings.warn("lbfgs failed to converge", ConvergenceWarning, stacklevel=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kriging().fit(MEASURED, VALUES)
    monkeypatch.setattr(GaussianProcessRegressor, "fit", fail)
    with pytest.warns(ConvergenceWarning, match="failed to converge"):
        kriging().fit(MEASURED, VALUES)


def test_prediction_before_the_first_fit_is_refused() -> None:
    with pytest.raises(RuntimeError, match="not been fitted"):
        kriging().predict(MEASURED)
