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
# Rows that nearly lie on a line can give predictions that are wrong by many orders of
# magnitude. NumPy's own tolerance would accept most of them.
_RANK_TOLERANCE = 1e-8

Predictor = Callable[[FloatMatrix], FloatVector]


class RBF(SurrogateModel):
    """Predicts with a smooth function that passes through the measured values.

    The function is a linear one plus a term for each measurement, which grows with the
    cube of the distance to it.

    Args:
        columns: The number of features that describe a candidate.
        interpolate: Builds SciPy's interpolator for rows and their values. It holds the
            settings.
    """

    def __init__(self, columns: int, interpolate: partial[Predictor]) -> None:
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
    def settings(self) -> dict[str, object]:
        """Every setting of its model, also those that no config can change."""
        return self._interpolate.keywords

    @property
    def minimum_training_samples(self) -> int:
        """The fewest measurements that determine the linear function."""
        return self._columns + 1

    def unusable_rows(self, X: FloatMatrix) -> str | None:
        """Say why it cannot be fitted to these rows.

        The rows have to spread in every direction. In two dimensions, for example, they
        must not all lie on one line.

        Args:
            X: The features of the candidates, one row per candidate.

        Returns:
            The reason, or ``None`` if the rows can be used.
        """
        rows = X[_first_copies(X)]
        needed = rows.shape[1] + 1
        if len(rows) < needed:
            return "too few distinct rows"
        if _rank(rows) < needed:
            return "rows lie in a lower-dimensional subspace"
        try:
            # Whether this works depends only on the rows, not on their values.
            self._interpolate(rows, np.zeros(len(rows)))
        except np.linalg.LinAlgError:
            return "the RBF system is singular"
        return None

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


def _rank(X: FloatMatrix) -> int:
    """Count the independent directions in which rows spread, plus one.

    Every column is scaled to its own range, as SciPy does it. A variable that has
    nearly converged therefore counts as much as the others.

    Args:
        X: At least one row.

    Returns:
        The number of columns plus one if the rows spread in every direction, and less
        if they do not.
    """
    lowest, highest = X.min(axis=0), X.max(axis=0)
    middle, half_width = (highest + lowest) / 2, (highest - lowest) / 2
    half_width[half_width == 0] = 1
    scaled = np.column_stack([np.ones(len(X)), (X - middle) / half_width])
    return int(np.linalg.matrix_rank(scaled, rtol=_RANK_TOLERANCE))
