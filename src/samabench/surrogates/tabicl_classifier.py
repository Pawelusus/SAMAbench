"""The TabICL classifier, a trained model that tells good candidates from bad ones."""

from typing import Any, Literal

import numpy as np

from samabench.core.arrays import BoolVector, FloatMatrix, FloatVector
from samabench.core.surrogate import (
    ClassificationSurrogateModel,
    InContextSurrogateModel,
    SurrogateMetadata,
    estimator_settings,
)
from samabench.registry.builtins import surrogates
from samabench.surrogates.tabicl import WEIGHTS, ensure_weights


class TabICLClassifierSurrogate(InContextSurrogateModel, ClassificationSurrogateModel):
    """Scores candidates with the classifier of TabICL 2.

    It is not trained any further. For every prediction, it reads the measurements again.

    Args:
        seed: The seed for TabICL's random numbers.
        good_share: The share of the measurements that count as good in a fit.
        device: What the calculations run on.
    """

    def __init__(self, seed: int, good_share: float, device: Literal["cpu"]) -> None:
        super().__init__(good_share)
        self._seed = seed
        self._device = device
        self._classifier: Any = None
        self._context_size = 0

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        file, sha256 = WEIGHTS["classifier"]
        return SurrogateMetadata(
            family="tabicl_classifier",
            model_id=file,
            revision=sha256,
            backend="torch",
            device=self._device,
            precision="float32",
            uses_in_context_learning=True,
        )

    @property
    def settings(self) -> dict[str, object]:
        """Every setting of its model, also those that no config can change."""
        return estimator_settings(self._classifier)

    @property
    def maximum_context_size(self) -> int:
        """The most rows a table had that TabICL was trained on.

        TabICL itself sets no limit.
        """
        return 48_000

    @property
    def context_size(self) -> int:
        """The number of measurements it stores now."""
        return self._context_size

    def prepare(self) -> None:
        """Check the weight file and build the model.

        Raises:
            ComponentError: If the weight file is not the expected one.
        """
        from tabicl import TabICLClassifier

        self._classifier = TabICLClassifier(
            model_path=ensure_weights("classifier"),
            allow_auto_download=False,
            device=self._device,
            random_state=self._seed,
        )

    def fit(self, X: FloatMatrix, good: BoolVector) -> None:
        """Store measurements and forget all earlier ones.

        Args:
            X: The features of the candidates, one row per candidate.
            good: Whether each candidate is good.

        Raises:
            RuntimeError: If ``prepare`` has not been called.
        """
        if self._classifier is None:
            raise RuntimeError("prepare has to be called before the first fit")
        self._classifier.fit(X, good)
        self._context_size = len(X)

    def score(self, X: FloatMatrix) -> FloatVector:
        """Say how likely other candidates are to be good.

        Args:
            X: Their features, one row per candidate.

        Returns:
            The probability of being good for each row.
        """
        # The columns are in the order of the labels: False, True.
        probabilities = self._classifier.predict_proba(X)[:, 1]
        return np.asarray(probabilities, dtype=np.float64)


@surrogates.register(
    "tabicl_classifier",
    example={"good_share": 0.3, "device": "cpu"},
    extra="surrogates",
)
def create_tabicl_classifier(
    *, seed: int, good_share: float, device: Literal["cpu"] = "cpu"
) -> TabICLClassifierSurrogate:
    """Build ``tabicl_classifier``.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        good_share: The share of the measurements that count as good in a fit, greater
            than 0 and less than 1.
        device: What the calculations run on. Only ``cpu`` is possible for now, so that
            a config gives the same results on every machine.
    """
    import tabicl  # noqa: F401  # shows at once if the package is missing

    return TabICLClassifierSurrogate(seed, good_share, device)
