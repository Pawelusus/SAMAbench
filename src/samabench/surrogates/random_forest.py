"""A surrogate that asks many decision trees (random forest)."""

from importlib.metadata import version
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.surrogate import (
    SurrogateMetadata,
    SurrogateModel,
    estimator_settings,
)
from samabench.registry.builtins import surrogates

AtLeastOne = Annotated[int, Field(ge=1)]
NotNegative = Annotated[float, Field(ge=0)]
Share = Annotated[float, Field(gt=0, le=1)]


class RandomForest(SurrogateModel):
    """Predicts with the mean of many decision trees.

    Each tree splits the search space into boxes and predicts the mean of the measured
    values in a box. The trees differ because each one learns from a random selection of the
    measurements.

    Args:
        forest: The ``RandomForestRegressor`` of scikit-learn to use.
    """

    def __init__(self, forest: Any) -> None:
        self._forest = forest

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        return SurrogateMetadata(
            family="random_forest",
            model_id=f"{self._forest.n_estimators}_trees",
            revision=version("scikit-learn"),
            backend="scikit-learn",
            device="cpu",
            precision="float64",
            uses_in_context_learning=False,
        )

    @property
    def settings(self) -> dict[str, object]:
        """Every setting of its model, also those that no config can change."""
        return estimator_settings(self._forest)

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements with which predictions can differ."""
        return 2

    def fit(self, X: FloatMatrix, y: FloatVector) -> None:
        """Learn from measurements and forget all earlier ones.

        Args:
            X: The features of the candidates, one row per candidate.
            y: The value to learn for each row; lower is better.
        """
        self._forest.fit(X, y)

    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict the values of other candidates.

        Args:
            X: Their features, one row per candidate.

        Returns:
            One value per row, never lower than the lowest value it was fitted to and never
            higher than the highest.
        """
        return np.asarray(self._forest.predict(X), dtype=np.float64)


@surrogates.register("random_forest", example={})
def create_random_forest(
    *,
    seed: int,
    n_estimators: AtLeastOne = 100,
    criterion: Literal["squared_error", "absolute_error"] = "squared_error",
    max_features: Share | Literal["sqrt", "log2"] = 1.0,
    max_depth: AtLeastOne | None = None,
    max_leaf_nodes: Annotated[int, Field(ge=2)] | None = None,
    min_samples_split: Annotated[int, Field(ge=2)] = 2,
    min_samples_leaf: AtLeastOne = 1,
    min_weight_fraction_leaf: Annotated[float, Field(ge=0, le=0.5)] = 0.0,
    min_impurity_decrease: NotNegative = 0.0,
    ccp_alpha: NotNegative = 0.0,
    bootstrap: bool = True,
    max_samples: Share | None = None,
) -> RandomForest:
    """Build ``random_forest``. The names and defaults are those of scikit-learn.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        n_estimators: The number of trees, at least 1.
        criterion: What each split makes as small as possible: the squared or the absolute
            distances to the prediction of a box.
        max_features: The share of the features that a tree can choose from at each split,
            above 0 and at most 1. ``sqrt`` and ``log2`` calculate their number.
        max_depth: The most splits from the top of a tree to a box, at least 1, or
            ``None`` for no limit.
        max_leaf_nodes: The most boxes of a tree, at least 2, or ``None`` for no limit.
        min_samples_split: The fewest measurements in a box that is split, at least 2.
        min_samples_leaf: The fewest measurements in a box, at least 1.
        min_weight_fraction_leaf: The same as a share of all measurements, from 0 to 0.5.
        min_impurity_decrease: How much a split has to improve the tree, at least 0.
        ccp_alpha: How strongly a finished tree is simplified, at least 0. With 0, it stays
            as it is.
        bootstrap: Whether each tree learns from a random selection. Otherwise, each one
            learns from all measurements.
        max_samples: The size of the random selection as a share of the measurements,
            above 0 and at most 1, or ``None`` for as many as there are measurements. One
            measurement can be selected several times.

    Raises:
        ValueError: If ``max_samples`` is set without ``bootstrap``.
    """
    from sklearn.ensemble import RandomForestRegressor

    if max_samples is not None and not bootstrap:
        raise ValueError("max_samples needs bootstrap")
    forest = RandomForestRegressor(
        n_estimators=n_estimators,
        criterion=criterion,
        max_features=max_features,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        min_weight_fraction_leaf=min_weight_fraction_leaf,
        min_impurity_decrease=min_impurity_decrease,
        ccp_alpha=ccp_alpha,
        bootstrap=bootstrap,
        max_samples=max_samples,
        random_state=seed,
    )
    return RandomForest(forest)
