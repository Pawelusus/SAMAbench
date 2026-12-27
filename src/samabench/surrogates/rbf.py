"""A surrogate that interpolates with radial basis functions (RBF)."""

from collections.abc import Callable
from functools import partial
from importlib.metadata import version

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector, IntVector
from samabench.core.search_space import SearchSpace
from samabench.core.surrogate import SurrogateMetadata, SurrogateModel
from samabench.registry.builtins import surrogates

_KERNEL = "cubic"

Predictor = Callable[[FloatMatrix], FloatVector]


class RBF(SurrogateModel):
    """Predicts with a smooth function that passes through the measured values.

    The function is a linear one plus a term for each measurement, which grows with the
    cube of the distance to it.

    Args:
        columns: The number of features that describe a candidate.
        interpolate: Builds SciPy's interpolator for rows and their values.
    """

    def __init__(
        self,
        columns: int,
        interpolate: Callable[[FloatMatrix, FloatVector], Predictor],
    ) -> None:
        self._columns = columns
        self._interpolate = interpolate
        self._predictor: Predictor | None = None

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        return SurrogateMetadata(
            family="rbf",
            model_id=_KERNEL,
            revision=version("scipy"),
            backend="scipy",
            device="cpu",
            precision="float64",
            uses_in_context_learning=False,
        )

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements that determine the linear function."""
        return self._columns + 1

    def fit(self, X: FloatMatrix, y: FloatVector) -> None:
        """Learn from measurements and forget all earlier ones.

        Of several equal rows, only the first is used.

        Args:
            X: The features of the candidates, one row per candidate.
            y: The value to learn for each row; lower is better.
        """
        rows = _first_copies(X)
        self._predictor = self._interpolate(X[rows], y[rows])

    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict the values of other candidates.

        Args:
            X: Their features, one row per candidate.

        Returns:
            One value per row, on the scale of the values it was fitted to.

        Raises:
            RuntimeError: If it has not been fitted yet.
        """
        if self._predictor is None:
            raise RuntimeError("the surrogate has not been fitted yet")
        return self._predictor(X)


@surrogates.register("rbf", example={})
def create_rbf(*, space: SearchSpace, smoothing: float = 0.0) -> RBF:
    """Build ``rbf``.

    Args:
        space: The run's search space.
        smoothing: How far the function may stay away from the measured values, at least
            0. With 0, it passes through all of them.

    Raises:
        ValueError: If ``smoothing`` is negative.
    """
    from scipy.interpolate import RBFInterpolator

    if smoothing < 0:
        raise ValueError("smoothing must be at least 0")
    interpolate = partial(
        RBFInterpolator, kernel=_KERNEL, degree=1, smoothing=smoothing
    )
    return RBF(_feature_count(space), interpolate)


def _feature_count(space: SearchSpace) -> int:
    """Count the features of a candidate, which can be more than its variables.

    Args:
        space: The run's search space.
    """
    middle = space.to_candidates(np.full((1, space.dimension), 0.5))
    return len(space.to_features(middle)[0])


def _first_copies(X: FloatMatrix) -> IntVector:
    """Find the rows that differ from all rows before them.

    Args:
        X: Any rows.

    Returns:
        Their positions, in ascending order.
    """
    return np.sort(np.unique(X, axis=0, return_index=True)[1])
