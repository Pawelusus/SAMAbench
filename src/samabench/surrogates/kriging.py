"""A surrogate that learns how far each measurement reaches (kriging)."""

import warnings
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

KernelName = Literal["matern_1_2", "matern_3_2", "matern_5_2", "squared_exponential"]

# How smooth the function of each Matern kernel is, called nu in scikit-learn.
_SMOOTHNESS = {"matern_1_2": 0.5, "matern_3_2": 1.5, "matern_5_2": 2.5}


class Kriging(SurrogateModel):
    """Predicts with a Gaussian process, a smooth function through the measured values.

    A candidate gets a value close to those of the measurements nearby. For every feature,
    each fit learns a length, which says how far a measurement reaches along it.

    Args:
        kernel: The shape of the function.
        minimum_length: The shortest length a fit can choose, above 0.
        maximum_length: The longest one, above the shortest.
        smoothing: How far the function may stay away from the measured values, at least
            1e-10.
        restarts: How many more searches for the lengths each fit makes.
        seed: The seed for the lengths with which these searches start.
    """

    def __init__(
        self,
        kernel: KernelName,
        minimum_length: float,
        maximum_length: float,
        smoothing: float,
        restarts: int,
        seed: int,
    ) -> None:
        self._kernel: KernelName = kernel
        self._limits = (minimum_length, maximum_length)
        self._smoothing = smoothing
        self._restarts = restarts
        self._seed = seed
        self._model: Any = None

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        return SurrogateMetadata(
            family="kriging",
            model_id=self._kernel,
            revision=version("scikit-learn"),
            backend="scikit-learn",
            device="cpu",
            precision="float64",
            uses_in_context_learning=False,
        )

    @property
    def settings(self) -> dict[str, object]:
        """Every setting of its model, also those that no config can change.

        ``length_scale`` is the length with which the search starts for every feature.
        """
        model = self._build(1)
        kernel = {
            **model.kernel.get_params(),
            "name": type(model.kernel).__name__,
            "length_scale": self._first_length(),
        }
        return {**estimator_settings(model), "kernel": kernel}

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements with which predictions can differ."""
        return 2

    def fit(self, X: FloatMatrix, y: FloatVector) -> None:
        """Learn from measurements and forget all earlier ones.

        scikit-learn warns if the search for the lengths fails. The best lengths it has
        found are then used.

        Args:
            X: The features of the candidates, one row per candidate.
            y: The value to learn for each row; lower is better.
        """
        model = self._build(X.shape[1])
        with warnings.catch_warnings():
            # Most fits have a length at a limit, and that is no problem.
            message = (
                "The optimal value found for dimension .* is close to the specified"
            )
            warnings.filterwarnings("ignore", message)
            self._model = model.fit(X, y)

    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict the values of other candidates.

        Args:
            X: Their features, one row per candidate.

        Returns:
            One value per row, on the scale of the values it was fitted to.

        Raises:
            RuntimeError: If it has not been fitted yet.
        """
        if self._model is None:
            raise RuntimeError("the surrogate has not been fitted yet")
        return np.asarray(self._model.predict(X), dtype=np.float64)

    def _build(self, features: int) -> Any:
        """Build scikit-learn's model.

        Args:
            features: The number of features that describe a candidate.
        """
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, Matern

        lengths = np.full(features, self._first_length())
        if self._kernel == "squared_exponential":
            kernel = RBF(lengths, self._limits)
        else:
            kernel = Matern(lengths, self._limits, nu=_SMOOTHNESS[self._kernel])
        return GaussianProcessRegressor(
            kernel,
            alpha=self._smoothing,
            n_restarts_optimizer=self._restarts,
            normalize_y=True,
            random_state=self._seed,
        )

    def _first_length(self) -> float:
        """Choose the length to start from: 1, or the limit closest to it."""
        shortest, longest = self._limits
        return min(max(1.0, shortest), longest)


@surrogates.register("kriging", example={})
def create_kriging(
    *,
    seed: int,
    kernel: KernelName = "matern_5_2",
    minimum_length: float = 0.3,
    maximum_length: float = 100.0,
    smoothing: float = 1e-10,
    restarts: Annotated[int, Field(ge=0)] = 0,
) -> Kriging:
    """Build ``kriging``.

    Args:
        seed: The seed of the surrogate, which the run supplies.
        kernel: The shape of the function. ``matern_1_2`` has sharp bends at the
            measurements, and each following one is smoother.
        minimum_length: The shortest length a fit can choose, above 0. A shorter one makes
            the surrogate predict badly with few measurements in many variables.
        maximum_length: The longest one, above the shortest. A feature with a very long
            length hardly matters.
        smoothing: How far the function may stay away from the measured values, as a share
            of their variance. With the default, which is also the lowest value, it passes
            through all of them.
        restarts: How many more times each fit searches for the lengths, starting from
            random ones. The best lengths of all searches are used.

    Raises:
        ValueError: If a value is outside its range.
    """
    if not 0 < minimum_length < maximum_length:
        raise ValueError(
            "minimum_length must be greater than 0 and less than maximum_length"
        )
    if smoothing < 1e-10:
        raise ValueError("smoothing must be at least 1e-10")
    limits = minimum_length, maximum_length
    return Kriging(kernel, *limits, smoothing, restarts, seed)
