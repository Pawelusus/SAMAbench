"""The records a run keeps and writes, one JSON line each."""

from dataclasses import dataclass

from samabench.core.arrays import FloatVector
from samabench.core.constants import SurrogateUpdateMode, SurrogateUpdateReason


@dataclass(frozen=True, slots=True, eq=False)
class MeasurementRecord:
    """The stored record of one objective evaluation.

    Args:
        evaluation_id: The number of the measurement within the run, from 1.
        iteration: The iteration that made it, from 1.
        batch_position: The candidate's place among those evaluated in that iteration,
            from 0.
        candidate: The evaluated candidate, read-only.
        objective: The raw value the problem returned.
        fitness: The same value, oriented so that lower is always better.
    """

    evaluation_id: int
    iteration: int
    batch_position: int
    candidate: FloatVector
    objective: float
    fitness: float


@dataclass(frozen=True, slots=True, eq=False)
class PredictionRecord:
    """The stored record of one prediction.

    ``iteration``, ``generation`` and ``position`` together identify it. A surrogate
    predicts either fitness or scores, so one of the two fields is always ``None``.

    Args:
        prediction_id: The number of the prediction within the run, from 1.
        iteration: The iteration that made it, from 1.
        generation: The optimizer's generation within the iteration, from 1.
        position: The candidate's place among those the optimizer proposed in that
            generation, from 0.
        candidate: The predicted candidate, read-only.
        predicted_fitness: The surrogate's estimate of the candidate's fitness; lower is
            better.
        predicted_score: The score that a classification surrogate gave the candidate;
            higher is better.
        surrogate_update_index: The ``update_index`` of the fit that produced the model.
        evaluation_id: The number of the candidate's measurement, or ``None`` if it was
            not evaluated.
    """

    prediction_id: int
    iteration: int
    generation: int
    position: int
    candidate: FloatVector
    predicted_fitness: float | None
    predicted_score: float | None
    surrogate_update_index: int
    evaluation_id: int | None


@dataclass(frozen=True, slots=True)
class SurrogateUpdateRecord:
    """The stored record of one surrogate fit, or of one that was due but skipped.

    A skipped fit has a ``skip_cause``, and ``None`` as its ``update_index``,
    ``targets`` and ``fit_seconds``.

    Args:
        update_index: The number of the fit within the run, from 0.
        iteration: The iteration in which the fit was due.
        completed_iterations: Iterations the run had completed by then.
        objective_evaluations: Objective evaluations the run had made by then.
        mode: What the update did to the surrogate.
        reason: Why the fit was due.
        skip_cause: Why the fit was skipped, or ``None`` if it was done.
        selected_rows: How many measurements were selected for the fit.
        evaluation_ids: The numbers of those measurements.
        data_hash: The SHA-256 of their numbers, candidates and fitness values.
        features: How candidates were scaled for the surrogate, by name.
        targets: How fitness values were scaled for the surrogate: the name of the
            method and its numbers.
        fit_seconds: How long the fit took.
    """

    update_index: int | None
    iteration: int
    completed_iterations: int
    objective_evaluations: int
    mode: SurrogateUpdateMode
    reason: SurrogateUpdateReason
    skip_cause: str | None
    selected_rows: int
    evaluation_ids: tuple[int, ...]
    data_hash: str
    features: str
    targets: dict[str, object] | None
    fit_seconds: float | None
