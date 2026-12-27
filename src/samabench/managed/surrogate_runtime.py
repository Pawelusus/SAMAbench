"""Checks and times every call to a surrogate."""

from time import perf_counter

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector, float_matrix, float_vector
from samabench.core.run_writer import SurrogateSeconds
from samabench.core.surrogate import InContextSurrogateModel, SurrogateModel
from samabench.errors import ContractError, IssueCode, component_errors


class SurrogateRuntime:
    """The only part of a run that calls the surrogate.

    Args:
        model: The surrogate.

    Raises:
        ContractError: If its metadata and its base class disagree about whether it
            learns in context.
    """

    def __init__(self, model: SurrogateModel) -> None:
        with component_errors("the surrogate's metadata"):
            in_context = model.metadata.uses_in_context_learning
        if in_context != isinstance(model, InContextSurrogateModel):
            raise _contract_error(
                f"{type(model).__name__} has to say that it uses in-context learning "
                "exactly if it is an InContextSurrogateModel"
            )
        self._model = model
        self._fit_seconds = 0.0
        self._predict_seconds = 0.0

    @property
    def learns_in_context(self) -> bool:
        """Whether the surrogate stores the measurements instead of training on them."""
        return isinstance(self._model, InContextSurrogateModel)

    @property
    def context_size(self) -> int:
        """The measurements it stores now, or 0 if it does not learn in context."""
        if not isinstance(self._model, InContextSurrogateModel):
            return 0
        with component_errors("the surrogate's context_size"):
            return self._model.context_size

    @property
    def seconds(self) -> SurrogateSeconds:
        """How long all fits and all predictions have taken so far."""
        return SurrogateSeconds(self._fit_seconds, self._predict_seconds)

    def unusable_rows(self, X: FloatMatrix) -> str | None:
        """Ask the surrogate whether it can be fitted to these rows.

        Args:
            X: The features of the measured candidates, one row per candidate.

        Returns:
            Why it cannot, or ``None`` if it can.

        Raises:
            ComponentError: If the surrogate raises an error.
            ContractError: If the rows are not finite, or there are fewer or more of
                them than the surrogate can use.
        """
        rows = self._training_rows(X)
        with component_errors("the surrogate's unusable_rows"):
            return self._model.unusable_rows(rows)

    def fit(self, X: FloatMatrix, y: FloatVector) -> float:
        """Fit the surrogate.

        Args:
            X: The features of the measured candidates, one row per candidate.
            y: The value to learn for each row.

        Returns:
            How long the fit took, in seconds.

        Raises:
            ComponentError: If the surrogate raises an error.
            ContractError: If the data is not finite, or there are fewer or more rows
                than the surrogate can use.
        """
        rows = self._training_rows(X)
        values = float_vector(y, "the training values", size=len(rows))
        _check_finite(values, "the training values")
        with component_errors("the surrogate's fit"):
            start = perf_counter()
            self._model.fit(rows, values)
            seconds = perf_counter() - start
        self._fit_seconds += seconds
        return seconds

    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict the values of candidates.

        Args:
            X: Their features, one row per candidate.

        Returns:
            One value per row, on the scale of the values the surrogate was fitted to.

        Raises:
            ComponentError: If the surrogate raises an error.
            ContractError: If it does not return one finite number per row.
        """
        with component_errors("the surrogate's predict"):
            start = perf_counter()
            predicted = self._model.predict(X)
            self._predict_seconds += perf_counter() - start
        values = float_vector(predicted, "the surrogate's predictions", size=len(X))
        _check_finite(values, "the surrogate's predictions")
        return values

    def _training_rows(self, X: FloatMatrix) -> FloatMatrix:
        """Check the rows for a fit.

        Args:
            X: The features of the measured candidates, one row per candidate.

        Returns:
            A read-only copy of the rows.

        Raises:
            ContractError: If they are not finite, or there are fewer or more of them
                than the surrogate can use.
        """
        rows = float_matrix(X, "the training features")
        _check_finite(rows, "the training features")
        with component_errors("the surrogate's limits"):
            fewest = self._model.minimum_training_samples
            most = len(rows)
            if isinstance(self._model, InContextSurrogateModel):
                most = self._model.maximum_context_size
        if not fewest <= len(rows) <= most:
            limit = f"at least {fewest}" if len(rows) < fewest else f"at most {most}"
            raise _contract_error(
                f"the surrogate needs {limit} measurements, but gets {len(rows)}"
            )
        return rows


def _check_finite(array: FloatMatrix, name: str) -> None:
    """Refuse an array that holds NaN or infinity.

    Args:
        array: A matrix or a vector.
        name: What it is, for the error message.
    """
    if not np.isfinite(array).all():
        raise _contract_error(f"{name} must be finite")


def _contract_error(message: str) -> ContractError:
    """Build the error for a surrogate that breaks the rules of its interface.

    Args:
        message: What is wrong.
    """
    return ContractError(IssueCode.INTERNAL_CONTRACT_ERROR, message)
