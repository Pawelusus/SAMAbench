"""The TabPFN surrogate, a trained model that learns in context."""

import hashlib
from pathlib import Path
from typing import Any, Literal

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.surrogate import InContextSurrogateModel, SurrogateMetadata
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import surrogates

# The one model this version of SAMAbench uses, and the SHA-256 of its file.
WEIGHTS_FILE = "tabpfn-v3.5-20260909.safetensors"
WEIGHTS_SHA256 = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"


class TabPFN(InContextSurrogateModel):
    """Predicts with TabPFN 3.5, a neural network that was trained on many other tables.

    It is not trained any further. For every prediction, it reads the measurements again.

    Args:
        seed: The seed for TabPFN's random numbers.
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
            family="tabpfn",
            model_id=WEIGHTS_FILE,
            revision=WEIGHTS_SHA256,
            backend="torch",
            device=self._device,
            precision="float32",
            uses_in_context_learning=True,
        )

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
            ModelVersion.V3_5,
            model_path=ensure_weights(),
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

    TabPFN downloads it to its own cache folder. The first time, this opens a browser to
    log in to Prior Labs and to accept the licence.

    Returns:
        Where the file is.

    Raises:
        ComponentError: If the download fails, or the file is not the expected one.
    """
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import download_model, get_cache_dir

    path = Path(get_cache_dir()) / WEIGHTS_FILE
    if not path.exists():
        # It returns the errors instead of raising them.
        result = download_model(
            path,
            version=ModelVersion.V3_5,
            which="regressor",
            model_name=WEIGHTS_FILE,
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
    if fingerprint != WEIGHTS_SHA256:
        raise ComponentError(
            IssueCode.COMPONENT_ERROR,
            f"{path} is not the expected weight file: its SHA-256 is {fingerprint}, not "
            f"{WEIGHTS_SHA256}; delete it to download it again",
        )
    return path


@surrogates.register("tabpfn", example={"device": "cpu"}, extra="surrogates")
def create_tabpfn(*, seed: int, device: Literal["cpu"] = "cpu") -> TabPFN:
    """Build ``tabpfn``.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        device: What the calculations run on. Only ``cpu`` is possible for now, so that
            a config gives the same results on every machine.
    """
    import tabpfn  # noqa: F401  # shows at once if the package is missing

    return TabPFN(seed, device)
