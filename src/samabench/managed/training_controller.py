"""Fits the surrogate when it is due, and predicts with it."""

import warnings
from dataclasses import asdict, replace
from hashlib import sha256

from samabench.core.archive_management import ArchiveManagement, TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.constants import SurrogateUpdateMode, SurrogateUpdateReason
from samabench.core.records import SurrogateUpdateRecord
from samabench.core.run_writer import SurrogateFits, SurrogateSeconds
from samabench.core.search_space import SearchSpace
from samabench.core.training import TrainingState, TrainingStrategy
from samabench.errors import (
    ComponentError,
    ContractError,
    IssueCode,
    component_errors,
)
from samabench.managed.labels import good_measurements
from samabench.managed.normalization import FitnessScale, Normalization
from samabench.managed.surrogate_runtime import SurrogateRuntime


class SurrogateTrainingController:
    """Looks after the surrogate of a run.

    It asks the training strategy when a fit is due and archive management which
    measurements to use, and it scales what goes into the surrogate and what comes out.
    For a classification surrogate, it decides which measurements are good.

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
        self._skips = 0
        self._skip_streak = 0
        self._longest_skip_streak = 0
        self._scale: FitnessScale | None = None
        self._measurements_at_fit = 0
        self._iterations_at_fit = 0

    @property
    def predicts_scores(self) -> bool:
        """Whether ``predict`` returns scores instead of fitness values."""
        return self._runtime.good_share is not None

    @property
    def surrogate_fits(self) -> SurrogateFits:
        """How many fits were done and skipped so far."""
        return SurrogateFits(self._fits, self._skips, self._longest_skip_streak)

    @property
    def surrogate_seconds(self) -> SurrogateSeconds:
        """How long all fits and all predictions have taken so far."""
        return self._runtime.seconds

    def update_if_due(
        self, view: ArchiveView, completed_iterations: int, reference: FloatMatrix
    ) -> SurrogateUpdateRecord | None:
        """Fit the surrogate, if the training strategy asks for it.

        If the surrogate cannot use the selected measurements, the fit is skipped with a
        warning. The previous model stays in use, and the fit stays due. This also
        happens if none of them is better than the others and the surrogate needs good
        and bad ones.

        Args:
            view: All measurements made so far.
            completed_iterations: Iterations the run has completed.
            reference: The candidates that the surrogate has to predict next.

        Returns:
            The record of the fit or of the skipped one, or ``None`` if none was due.

        Raises:
            ComponentError: If a component raises an error, or the surrogate cannot use
                the measurements of its first fit.
            ContractError: If the first fit is not asked for, or archive management
                selects a wrong number of measurements.
        """
        reason = self._reason_to_fit(view, completed_iterations)
        if reason is None:
            return None
        data = self._select(view, reference)
        rows = self._normalization.to_features(data.X, self._space)
        skip_cause = self._runtime.unusable_rows(rows)
        share, good = self._runtime.good_share, None
        if share is not None and skip_cause is None:
            good = good_measurements(data.fitness, share)
            if good is None:
                skip_cause = "all selected measurements have the same fitness"
        # This describes a skipped fit; a fit that is done changes it below.
        record = SurrogateUpdateRecord(
            update_index=None,
            iteration=completed_iterations + 1,
            completed_iterations=completed_iterations,
            objective_evaluations=len(view.X),
            mode=SurrogateUpdateMode.SKIPPED,
            reason=reason,
            skip_cause=skip_cause,
            selected_rows=len(data.X),
            evaluation_ids=tuple(data.evaluation_ids.tolist()),
            data_hash=_data_hash(data),
            features=self._normalization.features,
            targets=None,
            fit_seconds=None,
        )
        if skip_cause is not None:
            self._skip(record)
            return record
        scale = self._normalization.fitness_scale(data.fitness)
        if good is None:
            seconds = self._runtime.fit(rows, scale.scale(data.fitness))
        else:
            seconds = self._runtime.fit_labels(rows, good)
        record = replace(
            record,
            update_index=self._fits,
            mode=self._mode(),
            targets=asdict(scale),
            fit_seconds=seconds,
        )
        self._scale = scale
        self._fits += 1
        self._skip_streak = 0
        self._measurements_at_fit = len(view.X)
        self._iterations_at_fit = completed_iterations
        return record

    def predict(self, X: FloatMatrix) -> FloatVector:
        """Predict how good candidates are; this never fits the surrogate.

        Args:
            X: One candidate per row, all inside the space.

        Returns:
            The predicted fitness of each candidate, where lower is better. If
            ``predicts_scores`` is true, it is the score of each, where higher is better.

        Raises:
            ComponentError: If the surrogate raises an error.
            ContractError: If the surrogate has not been fitted yet, or does not return
                one finite number per candidate.
        """
        if self._scale is None:
            raise _contract_error("the surrogate cannot predict before its first fit")
        features = self._normalization.to_features(X, self._space)
        if self.predicts_scores:
            return self._runtime.score(features)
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

    def _skip(self, record: SurrogateUpdateRecord) -> None:
        """Keep the previous model, count the skipped fit and warn about it.

        Args:
            record: The record of the skipped fit.

        Raises:
            ComponentError: If there is no previous model.
        """
        if self._scale is None:
            raise ComponentError(
                IssueCode.COMPONENT_ERROR, f"first fit impossible: {record.skip_cause}"
            )
        self._skips += 1
        self._skip_streak += 1
        self._longest_skip_streak = max(self._longest_skip_streak, self._skip_streak)
        warnings.warn(
            f"iteration {record.iteration}: surrogate not refitted, keeping the "
            f"previous model: {record.skip_cause}",
            stacklevel=3,
        )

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
