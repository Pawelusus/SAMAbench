"""The TabPFN surrogate, a trained model that learns in context."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.surrogate import (
    InContextSurrogateModel,
    SurrogateMetadata,
    SurrogateModel,
    estimator_settings,
)
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import surrogates

ModelName = Literal["fast", "normal"]

# What TabPFN accepts for its settings.
AtLeastOne = Annotated[int, Field(ge=1)]
Positive = Annotated[float, Field(gt=0)]
Auto = Literal["auto"]


@dataclass(frozen=True, slots=True)
class Weights:
    """The weights of one of TabPFN's models.

    Args:
        file: The name of the weight file.
        sha256: The SHA-256 of the file.
        version: TabPFN's own name for the model.
    """

    file: str
    sha256: str
    version: str


# The models this version of SAMAbench can use.
WEIGHTS: dict[ModelName, Weights] = {
    "fast": Weights(
        file="tabpfn-v3.5-fast-20260909.safetensors",
        sha256="14e0b81285bca7a6d1ef121169f27f651f76dff49cad6c0b8779d5c836018550",
        version="v3.5-fast",
    ),
    "normal": Weights(
        file="tabpfn-v3.5-20260909.safetensors",
        sha256="ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3",
        version="v3.5",
    ),
}


class TabPFN(InContextSurrogateModel, SurrogateModel):
    """Predicts with TabPFN 3.5, a neural network that was trained on many other tables.

    It is not trained any further. For every prediction, it reads the measurements again.

    Args:
        seed: The seed for TabPFN's random numbers.
        device: What the calculations run on.
        model: Which of the two models it uses.
        chosen: TabPFN's own settings by name.
    """

    def __init__(
        self,
        seed: int,
        device: Literal["cpu"],
        model: ModelName,
        chosen: Mapping[str, object],
    ) -> None:
        self._seed = seed
        self._device = device
        self._chosen = chosen
        self._model: ModelName = model
        self._regressor: Any = None
        self._context_size = 0

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        weights = WEIGHTS[self._model]
        return SurrogateMetadata(
            family="tabpfn",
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
        return estimator_settings(self._regressor)

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements TabPFN accepts."""
        return 2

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
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion

        self._regressor = TabPFNRegressor.create_default_for_version(
            ModelVersion(WEIGHTS[self._model].version),
            **self._chosen,
            model_path=ensure_weights(self._model),
            device=self._device,
            random_state=self._seed,
        )

    def fit(self, X: FloatMatrix, y: FloatVector) -> None:
        """Store measurements and forget all earlier ones.

        Args:
            X: The features of the candidates, one row per candidate.
            y: The value to learn for each row; lower is better.

        Raises:
            RuntimeError: If ``prepare`` has not been called.
        """
        if self._regressor is None:
            raise RuntimeError("prepare has to be called before the first fit")
        self._regressor.fit(X, y)
        self._context_size = len(X)

    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict the values of other candidates.

        Args:
            X: Their features, one row per candidate.

        Returns:
            The mean of the predicted distribution for each row, on the scale of the
            values it was fitted to.
        """
        means = self._regressor.predict(X, output_type="mean")
        return np.asarray(means, dtype=np.float64)


def ensure_weights(model: ModelName = "fast") -> Path:
    """Find a weight file, or download it, and check that it is the right one.

    TabPFN downloads it to its own cache folder. The first time, this opens a browser to
    log in to Prior Labs and to accept the licence.

    Args:
        model: Which of the two models the file belongs to.

    Returns:
        Where the file is.

    Raises:
        ComponentError: If the download fails, or the file is not the expected one.
    """
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import download_model, get_cache_dir

    weights = WEIGHTS[model]
    path = Path(get_cache_dir()) / weights.file
    if not path.exists():
        # It returns the errors instead of raising them.
        result = download_model(
            path,
            version=ModelVersion(weights.version),
            which="regressor",
            model_name=weights.file,
        )
        if result != "ok":
            raise ComponentError(
                IssueCode.COMPONENT_ERROR,
                "TabPFN's weight file could not be downloaded: "
                f"{'; '.join(map(str, result))}\nStart the download in a terminal, "
                f"set TABPFN_TOKEN, or copy the file to {path}",
            )
    with path.open("rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
    if fingerprint != weights.sha256:
        raise ComponentError(
            IssueCode.COMPONENT_ERROR,
            f"{path} is not the expected weight file: its SHA-256 is {fingerprint}, not "
            f"{weights.sha256}; delete it to download it again",
        )
    return path


@surrogates.register("tabpfn", example={"device": "cpu"}, extra="surrogates")
def create_tabpfn(
    *,
    seed: int,
    model: ModelName = "fast",
    device: Literal["cpu"] = "cpu",
    n_estimators: AtLeastOne | Auto = "auto",
    softmax_temperature: Positive | Auto = "auto",
    average_before_softmax: bool | Auto = "auto",
) -> TabPFN:
    """Build ``tabpfn``. From ``n_estimators`` on, the parameters are those of TabPFN.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        model: Which of the two models of TabPFN 3.5 to use. ``fast`` is smaller and
            quicker than ``normal``.
        device: What the calculations run on. Only ``cpu`` is possible for now, so that
            a config gives the same results on every machine.
        n_estimators: How many times the model predicts, each time with the table arranged
            differently, at least 1. The mean of all is used, and the time grows with it.
            ``auto`` means 8, or more for tables with very many features.
        softmax_temperature: How evenly the model spreads the probabilities over the
            possible values, above 0. Higher numbers spread them more. ``auto`` uses the
            value stored with the weights.
        average_before_softmax: Whether the mean of the predictions is taken before they
            become probabilities, or after it. ``auto`` uses the choice stored with the
            weights.
    """
    import tabpfn  # noqa: F401  # shows at once if the package is missing

    chosen = {
        "n_estimators": n_estimators,
        "softmax_temperature": softmax_temperature,
        "average_before_softmax": average_before_softmax,
    }
    return TabPFN(seed, device, model, chosen)
