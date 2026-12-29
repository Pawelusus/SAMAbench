"""A surrogate that interpolates with radial basis functions (RBF)."""

from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from itertools import combinations_with_replacement
from math import comb
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from samabench.core.arrays import FloatMatrix, FloatVector, IntVector
from samabench.core.search_space import SearchSpace
from samabench.core.surrogate import SurrogateMetadata, SurrogateModel
from samabench.registry.builtins import surrogates

KernelName = Literal[
    "linear",
    "thin_plate_spline",
    "cubic",
    "quintic",
    "multiquadric",
    "inverse_multiquadric",
    "inverse_quadratic",
    "gaussian",
]
# With a lower degree, the equations of these kernels can have no unique solution.
_LOWEST_DEGREES = {"thin_plate_spline": 1, "cubic": 1, "quintic": 2}
# Another epsilon changes them no more than another smoothing does.
_WITHOUT_EPSILON = ("linear", "thin_plate_spline", "cubic", "quintic")
# Rows that nearly lie on a line can give predictions that are wrong by many orders of
# magnitude. NumPy's own tolerance would accept most of them.
_RANK_TOLERANCE = 1e-8

Predictor = Callable[[FloatMatrix], FloatVector]


class RBF(SurrogateModel):
    """Predicts with a smooth function that passes through the measured values.

    The function is a polynomial plus a term for each measurement, which depends on the
    distance to it.

    Args:
        terms: The number of terms of the polynomial.
        kernel: How the term of a measurement depends on the distance.
        degree: The highest power in the polynomial. 0 is a constant, 1 a linear function.
        interpolate: Builds SciPy's interpolator for rows and their values. It holds all
            settings, also the two above.
    """

    def __init__(
        self,
        terms: int,
        kernel: KernelName,
        degree: int,
        interpolate: partial[Predictor],
    ) -> None:
        self._kernel: KernelName = kernel
        self._degree = degree
        self._terms = terms
        self._interpolate = interpolate
        self._predictor: Predictor | None = None

    @property
    def metadata(self) -> SurrogateMetadata:
        """Which model it uses and how it is run."""
        return SurrogateMetadata(
            family="rbf",
            model_id=self._kernel,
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
        """The fewest measurements that determine the polynomial, and at least 2."""
        return max(self._terms, 2)

    def unusable_rows(self, X: FloatMatrix) -> str | None:
        """Say why it cannot be fitted to these rows.

        They have to determine the polynomial. For a linear one, they have to spread in
        every direction: in two dimensions, for example, they must not all lie on one line.

        Args:
            X: The features of the candidates, one row per candidate.

        Returns:
            The reason, or ``None`` if the rows can be used.
        """
        rows = X[_first_copies(X)]
        if len(rows) < self.minimum_training_samples:
            return "too few distinct rows"
        if _rank(rows, self._degree) < self._terms:
            if self._degree == 1:
                return "rows lie in a lower-dimensional subspace"
            return "rows do not determine the polynomial"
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
def create_rbf(
    *,
    space: SearchSpace,
    kernel: KernelName = "cubic",
    epsilon: Annotated[float, Field(gt=0)] | None = None,
    degree: int | None = None,
    neighbors: int | None = None,
    smoothing: Annotated[float, Field(ge=0)] = 0.0,
) -> RBF:
    """Build ``rbf``. The parameters are those of SciPy.

    Args:
        space: The run's search space.
        kernel: How the term of a measurement depends on the distance to it.
        epsilon: How quickly this term changes with the distance, above 0. Only the last
            four kernels need it.
        degree: The highest power in the polynomial: 0 for a constant, 1 for a linear
            function. ``None`` chooses the lowest one that suits the kernel.
        neighbors: How many of the closest measurements each prediction uses, or ``None``
            for all. They have to determine the polynomial.
        smoothing: How far the function may stay away from the measured values, at least
            0. With 0, it passes through all of them.

    Raises:
        ValueError: If the kernel needs ``epsilon`` or a higher ``degree``, or the
            polynomial needs more ``neighbors``.
    """
    from scipy.interpolate import RBFInterpolator

    if epsilon is None:
        if kernel not in _WITHOUT_EPSILON:
            raise ValueError(f"the kernel {kernel} needs epsilon")
        epsilon = 1.0
    lowest = _LOWEST_DEGREES.get(kernel, 0)
    if degree is None:
        degree = lowest
    elif degree < lowest:
        raise ValueError(f"degree must be at least {lowest} with the kernel {kernel}")
    columns = _feature_count(space)
    terms = comb(columns + degree, degree)
    if neighbors is not None and neighbors < terms:
        raise ValueError(
            f"neighbors must be at least {terms} with {columns} variables and degree "
            f"{degree}"
        )
    interpolate = partial(
        RBFInterpolator,
        neighbors=neighbors,
        kernel=kernel,
        epsilon=epsilon,
        degree=degree,
        smoothing=smoothing,
    )
    return RBF(terms, kernel, degree, interpolate)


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


def _rank(X: FloatMatrix, degree: int) -> int:
    """Count how many terms of a polynomial some rows determine.

    Every column is scaled to its own range, as SciPy does it. A variable that has
    nearly converged therefore counts as much as the others.

    Args:
        X: At least one row.
        degree: The highest power in the polynomial.

    Returns:
        The number of its terms if the rows determine all of them, and less if they do
        not. For a linear function, this is the number of directions in which the rows
        spread, plus one.
    """
    lowest, highest = X.min(axis=0), X.max(axis=0)
    middle, half_width = (highest + lowest) / 2, (highest - lowest) / 2
    half_width[half_width == 0] = 1
    scaled = (X - middle) / half_width
    # One column for every product of up to ``degree`` features. The first one is 1.
    terms = [
        scaled[:, factors].prod(axis=1)
        for power in range(degree + 1)
        for factors in combinations_with_replacement(range(X.shape[1]), power)
    ]
    return int(np.linalg.matrix_rank(np.column_stack(terms), rtol=_RANK_TOLERANCE))
