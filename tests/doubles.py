"""Simple stand-ins for components, shared by the tests."""

from collections.abc import Callable, Sequence

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.constants import ObjectiveDirection, TellRule
from samabench.core.optimizer import OptimizerBase
from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)
from samabench.core.run_writer import RunStatus
from samabench.core.search_space import SearchSpace
from samabench.core.strategy import GenerationView, RunState, Selection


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

    identity = "function"
    dimension = 2
    space_replaceable = True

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
    """Proposes 0, 1, 2 and so on, and remembers how it is called."""

    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self.asked: list[int | None] = []
        self.told: list[tuple[FloatMatrix, FloatVector]] = []

    def ask(self, count: int | None = None) -> object:
        self.asked.append(count)
        return [[float(row)] for row in range(count or self.batch_size)]

    def tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
        self.told.append((candidates, fitness))

    def diagnostics(self) -> dict[str, object]:
        return {"tells": len(self.told)}


class FixedStrategy:
    """Always selects the same rows, and remembers what it is shown."""

    def __init__(self, rows: object, required: object, tell: TellRule) -> None:
        self.selection = Selection(np.asarray(rows), tell)
        self.required = required
        self.states: list[RunState] = []
        self.views: list[GenerationView] = []

    def required_evaluations(self, state: RunState) -> object:
        self.states.append(state)
        return self.required

    def select(self, view: GenerationView) -> Selection:
        self.views.append(view)
        return self.selection
