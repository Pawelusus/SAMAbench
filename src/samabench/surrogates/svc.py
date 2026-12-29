"""A surrogate that separates good from bad candidates with a support vector machine."""

from importlib.metadata import version
from typing import Any, Literal

import numpy as np

from samabench.core.arrays import BoolVector, FloatMatrix, FloatVector
from samabench.core.surrogate import (
    ClassificationSurrogateModel,
    SurrogateMetadata,
    estimator_settings,
)
from samabench.registry.builtins import surrogates

# The most steps of one fit. scikit-learn has no limit, and some settings need very many
# steps. It counts steps and not seconds, so that equal runs give equal results.
_MAXIMUM_STEPS = 1_000_000


class SVCSurrogate(ClassificationSurrogateModel):
    """Scores candidates with a support vector machine, a classifier (SVC).

    It draws a boundary between the good and the bad measurements. The score is a
    measure of the distance from it, positive on the good side.

    Args:
        good_share: The share of the measurements that count as good in a fit.
        classifier: The ``SVC`` of scikit-learn to use.
    """

    def __init__(self, good_share: float, classifier: Any) -> None:
        super().__init__(good_share)
        self._classifier = classifier

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        return SurrogateMetadata(
            family="svc",
            model_id=self._classifier.kernel,
            revision=version("scikit-learn"),
            backend="scikit-learn",
            device="cpu",
            precision="float64",
            uses_in_context_learning=False,
        )

    @property
    def settings(self) -> dict[str, object]:
        """Every setting of its model, also those that no config can change."""
        return estimator_settings(self._classifier)

    def fit(self, X: FloatMatrix, good: BoolVector) -> None:
        """Learn from measurements and forget all earlier ones.

        scikit-learn warns if the limit of steps is reached. The unfinished model is then
        used.

        Args:
            X: The features of the candidates, one row per candidate.
            good: Whether each candidate is good.
        """
        self._classifier.fit(X, good)

    def score(self, X: FloatMatrix) -> FloatVector:
        """Say how far other candidates are on the good side.

        Args:
            X: Their features, one row per candidate.

        Returns:
            One score per row; higher is better.
        """
        return np.asarray(self._classifier.decision_function(X), dtype=np.float64)


@surrogates.register("svc", example={"good_share": 0.3})
def create_svc(
    *,
    good_share: float,
    C: float = 1.0,
    gamma: float | Literal["scale", "auto"] = "scale",
    class_weight: Literal["balanced"] | None = None,
    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = "rbf",
) -> SVCSurrogate:
    """Build ``svc``. Apart from ``good_share``, the parameters are those of scikit-learn.

    Args:
        good_share: The share of the measurements that count as good in a fit, greater
            than 0 and less than 1.
        C: How much a measurement on the wrong side of the boundary counts, above 0. The
            higher the number, the closer the boundary follows the measurements.
        gamma: How quickly the influence of a measurement falls with the distance, above
            0. ``scale`` and ``auto`` calculate it from the measurements. The kernel
            ``linear`` does not use it.
        class_weight: With ``balanced``, the good and the bad measurements count equally
            much, however many there are of each.
        kernel: The shape of the boundary.

    Raises:
        ValueError: If ``C`` or ``gamma`` is not above 0, or ``good_share`` is not
            between 0 and 1.
    """
    from sklearn.svm import SVC

    if not C > 0:
        raise ValueError("C must be greater than 0")
    if not isinstance(gamma, str) and not gamma > 0:
        raise ValueError("gamma must be greater than 0")
    classifier = SVC(
        C=C,
        gamma=gamma,
        class_weight=class_weight,
        kernel=kernel,
        max_iter=_MAXIMUM_STEPS,
    )
    return SVCSurrogate(good_share, classifier)
