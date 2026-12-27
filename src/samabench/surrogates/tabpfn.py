"""The TabPFN surrogate, a trained model that learns in context."""

from typing import Any, Literal

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.surrogate import InContextSurrogateModel, SurrogateMetadata
from samabench.registry.builtins import surrogates

WEIGHTS_FILE = "tabpfn-v3.5-20260909.safetensors"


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
            revision="3.5",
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
        """Build the model. It is loaded at the first fit."""
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion

        self._regressor = TabPFNRegressor.create_default_for_version(
            ModelVersion.V3_5, device=self._device, random_state=self._seed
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
