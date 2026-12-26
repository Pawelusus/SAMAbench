"""Simple stand-ins for components, shared by the tests."""

from collections.abc import Callable, Sequence

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.core.optimizer import OptimizerBase
from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)
from samabench.core.run_writer import RunStatus
from samabench.core.search_space import SearchSpace


class InMemoryRunWriter:
    """Keeps what a run reports, instead of writing files."""

    def __init__(self) -> None:
        self.measurements: list[MeasurementRecord] = []
        self.predicted: list[PredictionRecord] = []
        self.surrogate_updates: list[SurrogateUpdateRecord] = []
        self.statuses: list[RunStatus] = []

    def measurement(self, record: MeasurementRecord) -> None:
        self.measurements.append(record)

    def predictions(self, records: Sequence[PredictionRecord]) -> None:
        self.predicted.extend(records)

    def surrogate_update(self, record: SurrogateUpdateRecord) -> None:
        self.surrogate_updates.append(record)

    def iteration_completed(self, status: RunStatus) -> None:
        self.statuses.append(status)


class FunctionProblem:
    """Calculates the objective value of each candidate with a function."""

    def __init__(
        self,
        function: Callable[[FloatVector], float],
        direction: ObjectiveDirection = ObjectiveDirection.MINIMIZE,
    ) -> None:
        self.function = function
        self.objective_direction = direction

    def evaluate_batch(self, X: FloatMatrix) -> Sequence[float]:
        return [self.function(row) for row in X]


class FixedDesign:
    """Proposes the candidates it is given."""

    def __init__(self, candidates: Sequence[Sequence[float]]) -> None:
        self.candidates = candidates
        self.size = len(candidates)

    def generate(self, space: SearchSpace) -> object:
        return self.candidates


class RecordingOptimizer(OptimizerBase):
    """Remembers what it is told."""

    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self.told: list[tuple[FloatMatrix, FloatVector]] = []

    def tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
        self.told.append((candidates, fitness))

    def diagnostics(self) -> dict[str, object]:
        return {"tells": len(self.told)}
