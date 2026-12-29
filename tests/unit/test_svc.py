from typing import Any

import numpy as np
import pytest
from sklearn.svm import SVC

from samabench.errors import ComponentError
from samabench.registry.builtins import surrogates


def svc(**parameters: object) -> Any:
    return surrogates.create("svc", {"good_share": 0.3, **parameters})


def test_scores_are_positive_on_the_good_side() -> None:
    model = svc()
    measured = np.array([[0.0, 0.1], [0.1, 0.0], [1.0, 0.9], [0.9, 1.0]])
    model.fit(measured, np.array([True, True, False, False]))
    good, bad = model.score(np.array([[0.05, 0.05], [0.95, 0.95]]))
    assert good > 0 > bad


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"C": 10.0, "gamma": 0.5, "class_weight": "balanced", "kernel": "poly"},
        {"gamma": "auto", "degree": 2, "coef0": 1.5, "shrinking": False, "tol": 0.1},
        {"max_iter": 50},
    ],
)
def test_settings_and_their_defaults_are_those_of_scikit_learn(
    parameters: dict[str, Any],
) -> None:
    expected = SVC(**{"max_iter": 1_000_000, **parameters})
    assert svc(**parameters).settings == expected.get_params()


def test_metadata_names_the_kernel() -> None:
    metadata = svc(kernel="poly").metadata
    assert (metadata.family, metadata.model_id) == ("svc", "poly")


@pytest.mark.parametrize(
    "name,value", [("C", 0), ("gamma", 0), ("tol", 0), ("degree", -1), ("max_iter", 0)]
)
def test_value_outside_its_range_is_refused(name: str, value: int) -> None:
    with pytest.raises(ComponentError, match=f"{name}.*should be"):
        svc(**{name: value})
