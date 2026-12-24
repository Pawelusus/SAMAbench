"""The records a run keeps and writes, one JSON line each."""

from dataclasses import dataclass

from samabench.core.enums import SurrogateUpdateMode, SurrogateUpdateReason


@dataclass(frozen=True, slots=True)
class MeasurementRecord:
    """The stored record of one objective evaluation.

    ``objective`` is the raw value the problem returned. ``fitness`` is the same value
    oriented so that lower is always better.
    """

    evaluation_id: int
    iteration: int
    batch_position: int
    candidate: tuple[float, ...]
    objective: float
    fitness: float


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """The stored record of one prediction.

    ``iteration``, ``generation`` and ``position`` together identify it: ``generation``
    counts the optimizer's generations within the iteration, from 1, and ``position`` is
    the candidate's index among those the optimizer proposed in that generation.
    ``evaluation_id`` names the candidate's measurement, or is ``None`` if it has none.
    """

    prediction_id: int
    iteration: int
    generation: int
    position: int
    candidate: tuple[float, ...]
    predicted_fitness: float
    surrogate_update_index: int
    evaluation_id: int | None


@dataclass(frozen=True, slots=True)
class SurrogateUpdateRecord:
    """The stored record of one surrogate fit, or of one that was due but skipped.

    ``evaluation_ids`` names the measurements selected for the fit, and ``data_hash``
    identifies their content. ``features`` and ``targets`` describe how candidates and
    fitness values were scaled for the surrogate. A skipped fit has a ``skip_cause``,
    and no ``update_index``, ``targets`` or ``fit_seconds``.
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
