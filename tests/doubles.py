"""Simple stand-ins for components, shared by the tests."""

from collections.abc import Callable, Sequence

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)


class InMemoryRunWriter:
    """Keeps what a run reports, instead of writing files."""

    def __init__(self) -> None:
        self.measurements: list[MeasurementRecord] = []
        self.predicted: list[PredictionRecord] = []
        self.surrogate_updates: list[SurrogateUpdateRecord] = []

    def measurement(self, record: MeasurementRecord) -> None:
        self.measurements.append(record)

    def predictions(self, records: Sequence[PredictionRecord]) -> None:
        self.predicted.extend(records)

    def surrogate_update(self, record: SurrogateUpdateRecord) -> None:
        self.surrogate_updates.append(record)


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
