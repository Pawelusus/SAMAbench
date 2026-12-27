"""The TabICL surrogate, a trained model that learns in context."""

import hashlib
from pathlib import Path
from typing import Any, Literal

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.surrogate import (
    InContextSurrogateModel,
    SurrogateMetadata,
    SurrogateModel,
)
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import surrogates

# The one model this version of SAMAbench uses, and the SHA-256 of its file.
WEIGHTS_FILE = "tabicl-regressor-v2-20260212.ckpt"
WEIGHTS_SHA256 = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"

# Where Hugging Face has it. The commit never changes, unlike the newest version there.
WEIGHTS_REPOSITORY = "jingang/TabICL"
WEIGHTS_COMMIT = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"


class TabICL(InContextSurrogateModel, SurrogateModel):
    """Predicts with TabICL 2, a neural network that was trained on many other tables.

    It is not trained any further. For every prediction, it reads the measurements again.

    Args:
        seed: The seed for TabICL's random numbers.
        device: What the calculations run on.
    """

    def __init__(self, seed: int, device: Literal["cpu"]) -> None:
        self._seed = seed
        self._device = device
        self._regressor: Any = None
        self._context_size = 0

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        return SurrogateMetadata(
            family="tabicl",
            model_id=WEIGHTS_FILE,
            revision=WEIGHTS_SHA256,
            backend="torch",
            device=self._device,
            precision="float32",
            uses_in_context_learning=True,
        )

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


def ensure_weights() -> Path:
    """Find the weight file, or download it, and check that it is the right one.

    It is downloaded to the cache folder of Hugging Face.

    Returns:
        Where the file is.

    Raises:
        ComponentError: If the file is not the expected one.
    """
    from huggingface_hub import hf_hub_download

    path = Path(
        hf_hub_download(WEIGHTS_REPOSITORY, WEIGHTS_FILE, revision=WEIGHTS_COMMIT)
    )
    with path.open("rb") as file:
        fingerprint = hashlib.file_digest(file, "sha256").hexdigest()
    if fingerprint != WEIGHTS_SHA256:
        # The path is a link. Deleting only the link would bring the same file back.
        raise ComponentError(
            IssueCode.COMPONENT_ERROR,
            f"{path.resolve()} is not the expected weight file: its SHA-256 is "
            f"{fingerprint}, not {WEIGHTS_SHA256}; delete it to download it again",
        )
    return path


@surrogates.register("tabicl", example={"device": "cpu"}, extra="surrogates")
def create_tabicl(*, seed: int, device: Literal["cpu"] = "cpu") -> TabICL:
    """Build ``tabicl``.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        device: What the calculations run on. Only ``cpu`` is possible for now, so that
            a config gives the same results on every machine.
    """
    import tabicl  # noqa: F401  # shows at once if the package is missing

    return TabICL(seed, device)
