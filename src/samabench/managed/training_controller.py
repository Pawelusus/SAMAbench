"""Fits the surrogate when it is due, and predicts with it."""

from dataclasses import asdict
from hashlib import sha256

from samabench.core.archive_management import ArchiveManagement, TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.constants import SurrogateUpdateMode, SurrogateUpdateReason
from samabench.core.records import SurrogateUpdateRecord
from samabench.core.run_writer import SurrogateSeconds
from samabench.core.search_space import SearchSpace
from samabench.core.training import TrainingState, TrainingStrategy
from samabench.errors import ContractError, IssueCode, component_errors
from samabench.managed.normalization import FitnessScale, Normalization
from samabench.managed.surrogate_runtime import SurrogateRuntime


class SurrogateTrainingController:
    """Looks after the surrogate of a run.

    It asks the training strategy when a fit is due and archive management which
    measurements to use, and it scales what goes into the surrogate and what comes out.

    Args:
        runtime: Calls the surrogate.
        training_strategy: Decides when the surrogate is fitted.
        archive_management: Selects the measurements for each fit.
        space: The run's search space.
        normalization: What is scaled for the surrogate.
        evaluation_budget: The most objective evaluations the run may make.
    """

    def __init__(
        self,
        *,
        runtime: SurrogateRuntime,
        training_strategy: TrainingStrategy,
        archive_management: ArchiveManagement,
        space: SearchSpace,
        normalization: Normalization,
        evaluation_budget: int,
    ) -> None:
        self._runtime = runtime
        self._training_strategy = training_strategy
        self._archive_management = archive_management
        self._space = space
        self._normalization = normalization
        self._evaluation_budget = evaluation_budget
        self._fits = 0
        self._scale: FitnessScale | None = None
        self._measurements_at_fit = 0
        self._iterations_at_fit = 0

    @property
    def surrogate_seconds(self) -> SurrogateSeconds:
        """How long all fits and all predictions have taken so far."""
        return self._runtime.seconds

    def update_if_due(
        self, view: ArchiveView, completed_iterations: int, reference: FloatMatrix
    ) -> SurrogateUpdateRecord | None:
        """Fit the surrogate, if the training strategy asks for it.

        Args:
            view: All measurements made so far.
            completed_iterations: Iterations the run has completed.
            reference: The candidates that the surrogate has to predict next.

        Returns:
            The record of the fit, or ``None`` if none was due.

        Raises:
            ComponentError: If a component raises an error.
            ContractError: If the first fit is not asked for, or archive management
                selects a wrong number of measurements.
        """
        reason = self._reason_to_fit(view, completed_iterations)
        if reason is None:
            return None
        data = self._select(view, reference)
        scale = self._normalization.fitness_scale(data.fitness)
        seconds = self._runtime.fit(
            self._normalization.to_features(data.X, self._space),
            scale.scale(data.fitness),
        )
        record = SurrogateUpdateRecord(
            update_index=self._fits,
            iteration=completed_iterations + 1,
            completed_iterations=completed_iterations,
            objective_evaluations=len(view.X),
            mode=self._mode(),
            reason=reason,
            skip_cause=None,
            selected_rows=len(data.X),
            evaluation_ids=tuple(data.evaluation_ids.tolist()),
            data_hash=_data_hash(data),
            features=self._normalization.features,
            targets=asdict(scale),
            fit_seconds=seconds,
        )
        self._scale = scale
        self._fits += 1
        self._measurements_at_fit = len(view.X)
        self._iterations_at_fit = completed_iterations
        return record

    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict the fitness of candidates; this never fits the surrogate.

        Args:
            X: One candidate per row, all inside the space.

        Returns:
            The predicted fitness of each candidate; lower is better.

        Raises:
            ComponentError: If the surrogate raises an error.
            ContractError: If the surrogate has not been fitted yet, or does not return
                one finite number per candidate.
        """
        if self._scale is None:
            raise _contract_error("the surrogate cannot predict before its first fit")
        features = self._normalization.to_features(X, self._space)
        return self._scale.restore(self._runtime.predict(features))

    def _reason_to_fit(
        self, view: ArchiveView, completed_iterations: int
    ) -> SurrogateUpdateReason | None:
        """Ask the training strategy whether a fit is due.

        Args:
            view: All measurements made so far.
            completed_iterations: Iterations the run has completed.

        Returns:
            Why it is due, or ``None`` if it is not.
        """
        state = TrainingState(
            completed_iterations=completed_iterations,
            objective_evaluations=len(view.X),
            measurements_since_update=len(view.X) - self._measurements_at_fit,
            iterations_since_update=completed_iterations - self._iterations_at_fit,
            update_count=self._fits,
            is_fitted=self._fits > 0,
            current_context_size=self._runtime.context_size,
        )
        with component_errors("the training strategy"):
            reason = self._training_strategy.decide(state).reason
        if reason is None and not state.is_fitted:
            raise _contract_error("the training strategy did not ask for the first fit")
        return reason

    def _select(self, view: ArchiveView, reference: FloatMatrix) -> TrainingData:
        """Ask archive management for the measurements to use.

        Args:
            view: All measurements made so far.
            reference: The candidates that the surrogate has to predict next.
        """
        with component_errors("archive management"):
            promised = self._archive_management.maximum_rows(self._evaluation_budget)
            data = self._archive_management.select(
                view, space=self._space, reference=reference
            )
            selected = len(data.X)
        expected = min(promised, len(view.X))
        if selected != expected:
            raise _contract_error(
                f"archive management selected {selected} measurements instead of "
                f"{expected}"
            )
        return data

    def _mode(self) -> SurrogateUpdateMode:
        """Name what a fit does to the surrogate."""
        mode = SurrogateUpdateMode
        if self._runtime.learns_in_context:
            return mode.CONTEXT_REPLACE if self._fits else mode.CONTEXT_INSTALL
        return mode.REFIT if self._fits else mode.INITIAL_FIT


def _data_hash(data: TrainingData) -> str:
    """Calculate a hash that is the same exactly for the same measurements.

    Args:
        data: The measurements selected for a fit.

    Returns:
        The SHA-256 of their numbers, candidates and fitness values.
    """
    digest = sha256(data.evaluation_ids.astype("<i8").tobytes())
    digest.update(data.X.astype("<f8").tobytes())
    digest.update(data.fitness.astype("<f8").tobytes())
    return f"sha256:{digest.hexdigest()}"


def _contract_error(message: str) -> ContractError:
    """Build the error for a component that breaks the rules of its interface.

    Args:
        message: What it did wrong.
    """
    return ContractError(IssueCode.INTERNAL_CONTRACT_ERROR, message)
