"""The TabPFN classifier, a trained model that tells good candidates from bad ones."""

from collections.abc import Mapping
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
from samabench.surrogates.tabpfn import (
    WEIGHTS,
    AtLeastOne,
    Auto,
    ModelName,
    Positive,
    ensure_weights,
)


class TabPFNClassifierSurrogate(InContextSurrogateModel, ClassificationSurrogateModel):
    """Scores candidates with TabPFN 3.5 as a classifier.

    It is not trained any further. For every prediction, it reads the measurements again.

    Args:
        seed: The seed for TabPFN's random numbers.
        good_share: The share of the measurements that count as good in a fit.
        device: What the calculations run on.
        model: Which of the two models it uses.
        chosen: TabPFN's own settings by name.
    """

    def __init__(
        self,
        seed: int,
        good_share: float,
        device: Literal["cpu"],
        model: ModelName,
        chosen: Mapping[str, object],
    ) -> None:
        super().__init__(good_share)
        self._seed = seed
        self._device = device
        self._chosen = chosen
        self._model: ModelName = model
        self._classifier: Any = None
        self._context_size = 0

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        weights = WEIGHTS[self._model]
        return SurrogateMetadata(
            family="tabpfn_classifier",
            model_id=weights.file,
            revision=weights.sha256,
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
        """The most measurements TabPFN accepts on a CPU."""
        return 5000

    @property
    def context_size(self) -> int:
        """The number of measurements it stores now."""
        return self._context_size

    def prepare(self) -> None:
        """Check the weight file and build the model.

        Raises:
            ComponentError: If the right weight file is not there and cannot be
                downloaded.
        """
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        self._classifier = TabPFNClassifier.create_default_for_version(
            ModelVersion(WEIGHTS[self._model].version),
            **self._chosen,
            model_path=ensure_weights(self._model),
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
    "tabpfn_classifier",
    example={"good_share": 0.3, "device": "cpu"},
    extra="surrogates",
)
def create_tabpfn_classifier(
    *,
    seed: int,
    good_share: float,
    model: ModelName = "fast",
    device: Literal["cpu"] = "cpu",
    n_estimators: AtLeastOne | Auto = "auto",
    softmax_temperature: Positive | Auto = "auto",
    average_before_softmax: bool | Auto = "auto",
    balance_probabilities: bool = False,
) -> TabPFNClassifierSurrogate:
    """Build ``tabpfn_classifier``.

    From ``n_estimators`` on, the parameters are those of TabPFN.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        good_share: The share of the measurements that count as good in a fit, greater
            than 0 and less than 1.
        model: Which of the two models of TabPFN 3.5 to use. ``fast`` is smaller and
            quicker than ``normal``.
        device: What the calculations run on. Only ``cpu`` is possible for now, so that
            a config gives the same results on every machine.
        n_estimators: How many times the model predicts, each time with the table arranged
            differently, at least 1. The mean of all is used, and the time grows with it.
            ``auto`` means 8, or more for tables with very many features.
        softmax_temperature: How evenly the model spreads the probabilities over the
            two answers, above 0. Higher numbers spread them more. ``auto`` uses the
            value stored with the weights.
        average_before_softmax: Whether the mean of the predictions is taken before they
            become probabilities, or after it. ``auto`` uses the choice stored with the
            weights.
        balance_probabilities: Whether the scores are corrected for the numbers of good and
            bad measurements. This does not change the order of the candidates.
    """
    import tabpfn  # noqa: F401  # shows at once if the package is missing

    chosen = {
        "n_estimators": n_estimators,
        "softmax_temperature": softmax_temperature,
        "average_before_softmax": average_before_softmax,
        "balance_probabilities": balance_probabilities,
    }
    return TabPFNClassifierSurrogate(seed, good_share, device, model, chosen)
