"""The TabICL surrogate, a trained model that learns in context."""

import hashlib
from collections.abc import Mapping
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

Task = Literal["regressor", "classifier"]

# What TabICL accepts for its settings.
AtLeastOne = Annotated[int, Field(ge=1)]
Positive = Annotated[float, Field(gt=0)]
NormMethod = Literal["none", "power", "quantile", "quantile_rtdl", "robust"]
NormMethods = Annotated[list[NormMethod], Field(min_length=1)]
ShuffleMethod = Literal["none", "shift", "random", "latin"]

# The weight file this version of SAMAbench uses for each task, and its SHA-256.
WEIGHTS: dict[Task, tuple[str, str]] = {
    "regressor": (
        "tabicl-regressor-v2-20260212.ckpt",
        "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
    ),
    "classifier": (
        "tabicl-classifier-v2-20260212.ckpt",
        "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
    ),
}

# Where Hugging Face has them. The commit never changes, unlike the newest version there.
WEIGHTS_REPOSITORY = "jingang/TabICL"
WEIGHTS_COMMIT = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"


class TabICL(InContextSurrogateModel, SurrogateModel):
    """Predicts with TabICL 2, a neural network that was trained on many other tables.

    It is not trained any further. For every prediction, it reads the measurements again.

    Args:
        seed: The seed for TabICL's random numbers.
        device: What the calculations run on.
        chosen: TabICL's own settings by name.
    """

    def __init__(
        self, seed: int, device: Literal["cpu"], chosen: Mapping[str, object]
    ) -> None:
        self._seed = seed
        self._device = device
        self._chosen = chosen
        self._regressor: Any = None
        self._context_size = 0

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        file, sha256 = WEIGHTS["regressor"]
        return SurrogateMetadata(
            family="tabicl",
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
        return estimator_settings(self._regressor)

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements it is given.

        TabICL accepts a single one, but its predictions then make no sense.
        """
        return 2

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
        from tabicl import TabICLRegressor

        self._regressor = TabICLRegressor(
            **self._chosen,
            model_path=ensure_weights(),
            allow_auto_download=False,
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


def ensure_weights(task: Task = "regressor") -> Path:
    """Find a weight file, or download it, and check that it is the right one.

    It is downloaded to the cache folder of Hugging Face.

    Args:
        task: Which model the file belongs to. ``tabicl`` uses the regressor, and
            ``tabicl_classifier`` the classifier.

    Returns:
        Where the file is.

    Raises:
        ComponentError: If the file is not the expected one.
    """
    from huggingface_hub import hf_hub_download

    name, sha256 = WEIGHTS[task]
    path = Path(hf_hub_download(WEIGHTS_REPOSITORY, name, revision=WEIGHTS_COMMIT))
    with path.open("rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
    if fingerprint != sha256:
        # The path is a link. Deleting only the link would bring the same file back.
        raise ComponentError(
            IssueCode.COMPONENT_ERROR,
            f"{path.resolve()} is not the expected weight file: its SHA-256 is "
            f"{fingerprint}, not {sha256}; delete it to download it again",
        )
    return path


@surrogates.register("tabicl", example={"device": "cpu"}, extra="surrogates")
def create_tabicl(
    *,
    seed: int,
    device: Literal["cpu"] = "cpu",
    n_estimators: AtLeastOne = 8,
    norm_methods: NormMethods | None = None,
    feat_shuffle_method: ShuffleMethod = "latin",
    outlier_threshold: Positive = 4.0,
) -> TabICL:
    """Build ``tabicl``. From ``n_estimators`` on, the parameters are those of TabICL.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        device: What the calculations run on. Only ``cpu`` is possible for now, so that
            a config gives the same results on every machine.
        n_estimators: How many times the model predicts, each time with the table arranged
            differently, at least 1. The mean of all is used, and the time grows with it.
        norm_methods: How the features are changed first. The predictions take turns with
            the methods in this list. ``None`` means ``none`` and ``power``.
        feat_shuffle_method: How the order of the features differs between the predictions.
        outlier_threshold: How many standard deviations a feature may be away from its mean,
            above 0. Values further away are moved to this limit.
    """
    import tabicl  # noqa: F401  # shows at once if the package is missing

    chosen = {
        "n_estimators": n_estimators,
        "norm_methods": norm_methods,
        "feat_shuffle_method": feat_shuffle_method,
        "outlier_threshold": outlier_threshold,
    }
    return TabICL(seed, device, chosen)
