"""Simple stand-ins for components, shared by the tests."""

from collections.abc import Callable, Sequence

import numpy as np

from samabench.core.arrays import BoolVector, FloatMatrix, FloatVector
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
from samabench.core.surrogate import (
    ClassificationSurrogateModel,
    InContextSurrogateModel,
    SurrogateMetadata,
    SurrogateModel,
)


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


class PredictingStrategy:
    """Selects the rows with the lowest predicted fitness.

    Before that, some generations of each iteration receive only predictions.
    """

    def __init__(
        self,
        required: int,
        tell: TellRule = TellRule.EVALUATED_ONLY,
        prediction_generations: int = 0,
        limit: int = 0,
    ) -> None:
        self.required = required
        self.tell = tell
        self.prediction_generations = prediction_generations
        self.max_prediction_generations = limit
        self.views: list[GenerationView] = []

    def required_evaluations(self, state: RunState) -> int:
        return self.required

    def select(self, view: GenerationView) -> Selection:
        self.views.append(view)
        assert view.predictions is not None
        if view.generation <= self.prediction_generations:
            return Selection(np.empty(0, dtype=np.int64), TellRule.ALL_ROWS)
        order = np.argsort(view.predictions, kind="stable")
        return Selection(order[: self.required], self.tell)


class MeanSurrogate(SurrogateModel):
    """Predicts the mean of the values it was fitted to, and remembers all fits."""

    def __init__(self, minimum: int = 1) -> None:
        self.minimum = minimum
        self.fits: list[tuple[FloatMatrix, FloatVector]] = []

    @property
    def metadata(self) -> SurrogateMetadata:
        return SurrogateMetadata("mean", "mean", "1", "numpy", "cpu", "float64", False)

    @property
    def settings(self) -> dict[str, object]:
        return {}

    @property
    def minimum_training_samples(self) -> int:
        return self.minimum

    def fit(self, X: FloatMatrix, y: FloatVector) -> None:
        self.fits.append((X, y))

    def predict(self, X: FloatMatrix) -> FloatVector:
        return np.full(len(X), self.fits[-1][1].mean())


class NegatingSurrogate(MeanSurrogate):
    """Predicts minus the first variable, so later proposals look better."""

    def predict(self, X: FloatMatrix) -> FloatVector:
        return -X[:, 0]


class RefusingSurrogate(MeanSurrogate):
    """Cannot use the rows of some of the fits it is asked for."""

    def __init__(self, refused: set[int]) -> None:
        super().__init__()
        self.refused = refused
        self.offered: list[FloatMatrix] = []

    def unusable_rows(self, X: FloatMatrix) -> str | None:
        self.offered.append(X)
        return "rows on a line" if len(self.offered) in self.refused else None


class ScoringSurrogate(ClassificationSurrogateModel):
    """Returns the first variable as the score, and remembers all fits."""

    def __init__(self, good_share: float = 0.4) -> None:
        super().__init__(good_share)
        self.fits: list[tuple[FloatMatrix, BoolVector]] = []

    @property
    def metadata(self) -> SurrogateMetadata:
        return SurrogateMetadata("score", "x", "1", "numpy", "cpu", "float64", False)

    @property
    def settings(self) -> dict[str, object]:
        return {}

    def fit(self, X: FloatMatrix, good: BoolVector) -> None:
        self.fits.append((X, good))

    def score(self, X: FloatMatrix) -> FloatVector:
        return X[:, 0]


class MeanICL(InContextSurrogateModel, SurrogateModel):
    """Does the same as ``MeanSurrogate``, but learns in context."""

    def __init__(self, capacity: int = 3) -> None:
        self.capacity = capacity
        self.context: FloatVector = np.empty(0)

    @property
    def metadata(self) -> SurrogateMetadata:
        return SurrogateMetadata("mean", "icl", "1", "numpy", "cpu", "float64", True)

    @property
    def settings(self) -> dict[str, object]:
        return {}

    @property
    def maximum_context_size(self) -> int:
        return self.capacity

    @property
    def context_size(self) -> int:
        return len(self.context)

    def fit(self, X: FloatMatrix, y: FloatVector) -> None:
        self.context = y

    def predict(self, X: FloatMatrix) -> FloatVector:
        return np.full(len(X), self.context.mean())
