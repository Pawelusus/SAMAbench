from typing import Any

import pytest

from samabench.errors import ComponentError
from samabench.registry.builtins import surrogates


def random_forest(**parameters: object) -> Any:
    return surrogates.create("random_forest", parameters, seed=7)


def test_chosen_values_and_the_seed_reach_the_model() -> None:
    chosen = {
        "n_estimators": 20,
        "criterion": "absolute_error",
        "max_features": 0.5,
        "max_depth": 3,
        "max_leaf_nodes": 6,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "min_weight_fraction_leaf": 0.1,
        "min_impurity_decrease": 0.2,
        "ccp_alpha": 0.3,
        "bootstrap": True,
        "max_samples": 0.9,
    }
    model = random_forest(**chosen)
    assert model.metadata.model_id == "20_trees"
    assert model.settings.items() >= {**chosen, "random_state": 7}.items()


@pytest.mark.parametrize(
    "name,value",
    [
        ("n_estimators", 0),
        ("max_features", 0),
        ("max_features", 1.1),
        ("max_depth", 0),
        ("max_leaf_nodes", 1),
        ("min_samples_split", 1),
        ("min_samples_leaf", 0),
        ("min_weight_fraction_leaf", 0.6),
        ("min_impurity_decrease", -0.1),
        ("ccp_alpha", -0.1),
        ("max_samples", 0),
    ],
)
def test_value_outside_its_range_is_refused(name: str, value: float) -> None:
    with pytest.raises(ComponentError, match=f"{name}.*should be"):
        random_forest(**{name: value})


def test_size_of_a_selection_needs_a_selection() -> None:
    with pytest.raises(ComponentError, match="max_samples needs bootstrap"):
        random_forest(bootstrap=False, max_samples=0.5)
