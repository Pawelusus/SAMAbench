"""A surrogate that separates good from bad candidates with a support vector machine."""

from importlib.metadata import version
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from samabench.core.arrays import BoolVector, FloatMatrix, FloatVector
from samabench.core.surrogate import (
    ClassificationSurrogateModel,
    SurrogateMetadata,
    estimator_settings,
)
from samabench.registry.builtins import surrogates

Positive = Annotated[float, Field(gt=0)]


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
    C: Positive = 1.0,
    gamma: Positive | Literal["scale", "auto"] = "scale",
    class_weight: Literal["balanced"] | None = None,
    kernel: Literal["rbf", "linear", "poly", "sigmoid"] = "rbf",
    degree: Annotated[int, Field(ge=0)] = 3,
    coef0: float = 0.0,
    shrinking: bool = True,
    tol: Positive = 0.001,
    max_iter: Annotated[int, Field(ge=1)] = 1_000_000,
) -> SVCSurrogate:
    """Build ``svc``. Apart from ``good_share``, the parameters are those of scikit-learn.

    Their defaults are too, except ``max_iter``: scikit-learn has no limit, and some
    settings need very many steps. The limit counts steps and not seconds, so that equal
    runs give equal results.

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
        degree: The highest power in the kernel ``poly``, at least 0. Only this kernel uses
            it.
        coef0: The constant in the kernels ``poly`` and ``sigmoid``. The others do not use
            it.
        shrinking: Whether a fit may leave out measurements that seem not to matter, which
            is usually faster.
        tol: How exact a fit has to be before it stops, above 0. Lower is more exact.
        max_iter: The most steps of one fit, at least 1.

    Raises:
        ValueError: If ``good_share`` is not between 0 and 1.
    """
    from sklearn.svm import SVC

    classifier = SVC(
        C=C,
        gamma=gamma,
        class_weight=class_weight,
        kernel=kernel,
        degree=degree,
        coef0=coef0,
        shrinking=shrinking,
        tol=tol,
        max_iter=max_iter,
    )
    return SVCSurrogate(good_share, classifier)
