import math
from typing import Any

import numpy as np
import pytest

from samabench.core.constants import (
    FeatureNormalization,
    ObjectiveDirection,
    StopReason,
    TargetNormalization,
    TellRule,
)
from samabench.core.run_writer import SurrogateFits
from samabench.core.strategy import OptimizerDeclarations
from samabench.core.surrogate import BaseSurrogate
from samabench.errors import (
    ComponentError,
    ContractError,
    IssueCode,
    ObjectiveError,
    OutputError,
)
from samabench.managed.managed_algorithm import ManagedAlgorithm
from samabench.managed.normalization import Normalization
from samabench.managed.surrogate_runtime import SurrogateRuntime
from samabench.managed.training_controller import SurrogateTrainingController
from samabench.registry.builtins import archive_managements, training_strategies
from samabench.spaces.continuous_space import ContinuousSpace
from samabench.strategies.baseline import create_baseline
from tests.doubles import (
    FixedDesign,
    FixedStrategy,
    FunctionProblem,
    InMemoryRunWriter,
    MeanSurrogate,
    NegatingSurrogate,
    PredictingStrategy,
    RecordingOptimizer,
    ScoringSurrogate,
)

DESIGN = [[3.0], [1.0], [4.0], [1.5], [-1.0]]


def broken(*args: object) -> Any:
    raise RuntimeError("it is broken")


def build(**changes: Any) -> ManagedAlgorithm:
    """Builds an algorithm that minimizes the distance from 0, with some parts changed."""
    parts: dict[str, Any] = {
        "problem": FunctionProblem(lambda candidate: abs(candidate[0])),
        "space": ContinuousSpace([-5.0], [5.0]),
        "initial_design": FixedDesign(DESIGN),
        "optimizer": RecordingOptimizer(batch_size=3),
        "strategy": create_baseline(),
        "evaluation_budget": 12,
        **changes,
    }
    size = parts["optimizer"].batch_size
    parts.setdefault("declarations", OptimizerDeclarations(size, size, None))
    return ManagedAlgorithm(**parts)


def build_with(model: BaseSurrogate, **changes: Any) -> ManagedAlgorithm:
    """Builds an algorithm with a surrogate, which is fitted in every iteration."""
    space = ContinuousSpace([-5.0], [5.0])
    controller = SurrogateTrainingController(
        runtime=SurrogateRuntime(model),
        training_strategy=training_strategies.create("every_iteration", {}),
        archive_management=archive_managements.create("all_measurements", {}),
        space=space,
        normalization=Normalization(
            FeatureNormalization.IDENTITY, TargetNormalization.IDENTITY
        ),
        evaluation_budget=12,
    )
    return build(space=space, training_controller=controller, **changes)


@pytest.mark.parametrize(
    "direction,batch_size,candidates,fitness",
    [
        # 1.0 and -1.0 are equally good; the one evaluated first comes first.
        (ObjectiveDirection.MINIMIZE, 3, [[1.0], [-1.0], [1.5]], [1.0, 1.0, 1.5]),
        (ObjectiveDirection.MAXIMIZE, 2, [[4.0], [3.0]], [-4.0, -3.0]),
        (
            ObjectiveDirection.MINIMIZE,
            9,
            [[1.0], [-1.0], [1.5], [3.0], [4.0]],
            [1.0, 1.0, 1.5, 3.0, 4.0],
        ),
    ],
)
def test_optimizer_is_told_the_best_of_the_initial_design(
    direction: ObjectiveDirection,
    batch_size: int,
    candidates: list[list[float]],
    fitness: list[float],
) -> None:
    optimizer = RecordingOptimizer(batch_size)
    problem = FunctionProblem(lambda candidate: abs(candidate[0]), direction)
    writer = InMemoryRunWriter()
    build(optimizer=optimizer, problem=problem).run(writer)
    told_candidates, told_fitness = optimizer.told[0]
    assert told_candidates.tolist() == candidates
    assert told_fitness.tolist() == fitness
    assert not told_candidates.flags.writeable
    assert not told_fitness.flags.writeable
    first = writer.measurements[: len(DESIGN)]
    assert [list(record.candidate) for record in first] == DESIGN
    assert {record.iteration for record in first} == {1}


def test_status_describes_the_progress() -> None:
    writer = InMemoryRunWriter()
    algorithm = build()
    assert algorithm.status.best is None
    algorithm.run(writer)
    status = writer.statuses[0]
    assert (status.completed_iterations, status.objective_evaluations) == (1, 5)
    assert status.evaluation_budget == 12
    assert status.best is not None
    assert status.best.evaluation_id == 2
    assert status.optimizer_diagnostics == {"tells": 1}
    assert status.surrogate_fits is None
    assert status.surrogate_seconds is None


def test_times_of_all_evaluations_are_added_up(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr("samabench.managed.evaluation.perf_counter", lambda: clock[0])

    def fails_in_the_third_iteration(candidate: Any) -> float:
        clock[0] += 0.5
        if len(writer.measurements) == 9:
            raise RuntimeError("it is broken")
        return 1.0

    writer = InMemoryRunWriter()
    algorithm = build(problem=FunctionProblem(fails_in_the_third_iteration))
    assert algorithm.status.evaluation_seconds == 0.0
    with pytest.raises(ObjectiveError):
        algorithm.run(writer)
    assert [status.evaluation_seconds for status in writer.statuses] == [2.5, 4.0]
    assert algorithm.status.evaluation_seconds == 5.5


@pytest.mark.parametrize(
    "budget,iterations,evaluations", [(5, 1, 5), (7, 1, 5), (8, 2, 8), (12, 3, 11)]
)
def test_run_stops_when_the_next_iteration_does_not_fit(
    budget: int, iterations: int, evaluations: int
) -> None:
    writer = InMemoryRunWriter()
    algorithm = build(evaluation_budget=budget)
    assert algorithm.run(writer) is StopReason.BUDGET
    assert algorithm.status.completed_iterations == iterations
    assert [status.completed_iterations for status in writer.statuses] == list(
        range(1, iterations + 1)
    )
    assert [r.evaluation_id for r in writer.measurements] == list(
        range(1, evaluations + 1)
    )


def test_optimizer_is_told_every_evaluated_candidate() -> None:
    optimizer = RecordingOptimizer(batch_size=3)
    writer = InMemoryRunWriter()
    problem = FunctionProblem(lambda candidate: 10 + candidate[0])
    build(optimizer=optimizer, problem=problem, evaluation_budget=8).run(writer)
    candidates, fitness = optimizer.told[1]
    assert candidates.tolist() == [[0.0], [1.0], [2.0]]
    assert fitness.tolist() == [10.0, 11.0, 12.0]
    assert [(r.iteration, r.batch_position) for r in writer.measurements[5:]] == [
        (2, 0),
        (2, 1),
        (2, 2),
    ]


def test_only_selected_rows_are_evaluated_and_told() -> None:
    optimizer = RecordingOptimizer(batch_size=4)
    strategy = FixedStrategy([3, 1], 2, TellRule.EVALUATED_ONLY)
    writer = InMemoryRunWriter()
    build(optimizer=optimizer, strategy=strategy, evaluation_budget=7).run(writer)
    assert [list(r.candidate) for r in writer.measurements[5:]] == [[1.0], [3.0]]
    assert optimizer.told[1][0].tolist() == [[1.0], [3.0]]


def test_strategy_sees_the_budget_the_rows_and_the_archive() -> None:
    strategy = FixedStrategy([0], 1, TellRule.EVALUATED_ONLY)
    declarations = OptimizerDeclarations(3, 3, None)
    build(strategy=strategy, declarations=declarations, evaluation_budget=6).run(
        InMemoryRunWriter()
    )
    state, view = strategy.states[0], strategy.views[0]
    assert (state.iteration, state.remaining_budget) == (2, 1)
    assert state.declarations is declarations
    assert state.archive_view.X.tolist() == DESIGN
    assert (view.iteration, view.generation, view.remaining_budget) == (2, 1, 1)
    assert view.rows.tolist() == [[0.0], [1.0], [2.0]]
    assert view.predictions is None
    assert view.groups is None
    assert view.archive_view is state.archive_view
    assert [state.remaining_budget for state in strategy.states] == [1, 0]


@pytest.mark.parametrize("rows_per_ask,asked", [(3, None), (4, 4)])
def test_count_is_passed_only_if_it_differs_from_the_batch_size(
    rows_per_ask: int, asked: int | None
) -> None:
    optimizer = RecordingOptimizer(batch_size=3)
    declarations = OptimizerDeclarations(3, rows_per_ask, None)
    build(optimizer=optimizer, declarations=declarations, evaluation_budget=9).run(
        InMemoryRunWriter()
    )
    assert optimizer.asked == [asked]


def test_strategy_sees_the_groups_of_the_optimizer() -> None:
    optimizer: Any = RecordingOptimizer(batch_size=3)
    optimizer.candidate_groups = lambda: ([0, 0, 1], [1, 1])
    strategy = FixedStrategy([0, 2], 2, TellRule.EVALUATED_ONLY)
    build(
        optimizer=optimizer,
        strategy=strategy,
        declarations=OptimizerDeclarations(3, 3, 2),
    ).run(InMemoryRunWriter())
    assert strategy.views[0].groups is not None
    groups, quotas = strategy.views[0].groups
    assert (groups.tolist(), quotas.tolist()) == ([0, 0, 1], [1, 1])


@pytest.mark.parametrize(
    "proposal",
    [[[1.0], [2.0]], [[1.0], [2.0], [3.0, 4.0]], [[1.0], [math.nan], [2.0]], "abc"],
)
def test_invalid_proposal_is_a_contract_error(proposal: object) -> None:
    optimizer: Any = RecordingOptimizer(batch_size=3)
    optimizer.ask = lambda: proposal
    algorithm = build(optimizer=optimizer)
    with pytest.raises(ContractError, match="the optimizer's proposal"):
        algorithm.run(InMemoryRunWriter())
    assert algorithm.status.objective_evaluations == len(DESIGN)


@pytest.mark.parametrize(
    "rows,required,tell",
    [
        ([0, 0, 1], 2, TellRule.EVALUATED_ONLY),
        ([0, 3], 2, TellRule.EVALUATED_ONLY),
        ([-1, 0], 2, TellRule.EVALUATED_ONLY),
        ([0.0, 1.0], 2, TellRule.EVALUATED_ONLY),
        ([0, 1], 1, TellRule.EVALUATED_ONLY),
        ([0, 1], 2, TellRule.ALL_ROWS),
        (np.empty(0, dtype=np.int64), 2, TellRule.ALL_ROWS),
    ],
)
def test_invalid_selection_is_a_contract_error(
    rows: object, required: int, tell: TellRule
) -> None:
    algorithm = build(strategy=FixedStrategy(rows, required, tell))
    with pytest.raises(ContractError, match="the strategy"):
        algorithm.run(InMemoryRunWriter())
    assert algorithm.status.objective_evaluations == len(DESIGN)


@pytest.mark.parametrize("required", [0, -1, True, 1.0])
def test_strategy_has_to_require_at_least_one_evaluation(required: object) -> None:
    strategy = FixedStrategy([0], required, TellRule.EVALUATED_ONLY)
    with pytest.raises(ContractError, match="the strategy requires"):
        build(strategy=strategy).run(InMemoryRunWriter())


@pytest.mark.parametrize(
    "candidates",
    [[[1.0], [2.0, 3.0]], [[1.0, 2.0]], [["1"]], [[math.nan]], [[1.0], [5.1]]],
)
def test_invalid_design_is_a_contract_error(candidates: Any) -> None:
    with pytest.raises(ContractError, match="the initial design") as caught:
        build(initial_design=FixedDesign(candidates)).run(InMemoryRunWriter())
    assert caught.value.code is IssueCode.INTERNAL_CONTRACT_ERROR


def test_design_must_have_the_size_it_declares() -> None:
    design = FixedDesign(DESIGN)
    design.size = 4
    with pytest.raises(ContractError, match="the initial design"):
        build(initial_design=design).run(InMemoryRunWriter())


@pytest.mark.parametrize(
    "part,method,name,evaluations,completed",
    [
        ("initial_design", "generate", "the initial design", 0, 0),
        ("space", "contains", "the search space", 0, 0),
        ("optimizer", "tell", "the optimizer's tell", 5, 0),
        ("optimizer", "diagnostics", "the optimizer's diagnostics", 5, 1),
        (
            "strategy",
            "required_evaluations",
            "the strategy's required_evaluations",
            5,
            1,
        ),
        ("optimizer", "ask", "the optimizer's ask", 5, 1),
        ("strategy", "select", "the strategy's select", 5, 1),
    ],
)
def test_error_in_a_component_is_a_component_error(
    part: str, method: str, name: str, evaluations: int, completed: int
) -> None:
    component: Any = {
        "initial_design": FixedDesign(DESIGN),
        "space": ContinuousSpace([-5.0], [5.0]),
        "optimizer": RecordingOptimizer(batch_size=3),
        "strategy": FixedStrategy([0], 1, TellRule.EVALUATED_ONLY),
    }[part]
    setattr(component, method, broken)
    algorithm = build(**{part: component})
    writer = InMemoryRunWriter()
    with pytest.raises(ComponentError, match=f"{name} raised RuntimeError") as caught:
        algorithm.run(writer)
    assert caught.value.code is IssueCode.COMPONENT_ERROR
    assert len(writer.measurements) == evaluations
    assert algorithm.status.objective_evaluations == evaluations
    assert algorithm.status.completed_iterations == completed


def test_failed_evaluation_ends_the_run_before_the_optimizer_is_told() -> None:
    optimizer = RecordingOptimizer(batch_size=3)
    algorithm = build(problem=FunctionProblem(broken), optimizer=optimizer)
    with pytest.raises(ObjectiveError):
        algorithm.run(InMemoryRunWriter())
    assert optimizer.told == []


def test_error_of_the_writer_passes_through_unchanged() -> None:
    error = OutputError(IssueCode.OUTPUT_ERROR, "the disk is full")

    class FullDisk(InMemoryRunWriter):
        def iteration_completed(self, status: object) -> None:
            raise error

    with pytest.raises(OutputError) as caught:
        build().run(FullDisk())
    assert caught.value is error


def test_algorithm_runs_only_once() -> None:
    finished, failed = build(), build(problem=FunctionProblem(broken))
    finished.run(InMemoryRunWriter())
    with pytest.raises(ObjectiveError):
        failed.run(InMemoryRunWriter())
    for algorithm in (finished, failed):
        writer = InMemoryRunWriter()
        with pytest.raises(ContractError, match="only once"):
            algorithm.run(writer)
        assert writer.measurements == []


def test_strategy_selects_the_highest_scores() -> None:
    strategy = PredictingStrategy(2)
    writer = InMemoryRunWriter()
    build_with(ScoringSurrogate(), strategy=strategy, evaluation_budget=7).run(writer)
    predictions = strategy.views[0].predictions
    assert predictions is not None
    assert predictions.tolist() == [0.0, -1.0, -2.0]
    assert not predictions.flags.writeable
    assert [list(r.candidate) for r in writer.measurements[5:]] == [[1.0], [2.0]]
    assert [r.predicted_score for r in writer.predicted] == [0.0, 1.0, 2.0]
    assert [r.predicted_fitness for r in writer.predicted] == [None] * 3


def test_optimizer_is_never_told_scores() -> None:
    optimizer = RecordingOptimizer(batch_size=3)
    strategy = PredictingStrategy(2, TellRule.ALL_ROWS)
    algorithm = build_with(ScoringSurrogate(), optimizer=optimizer, strategy=strategy)
    with pytest.raises(ContractError, match="scores, which are no fitness values"):
        algorithm.run(InMemoryRunWriter())
    assert algorithm.status.objective_evaluations == len(DESIGN)
    assert len(optimizer.told) == 1


@pytest.mark.parametrize(
    "tell,candidates,fitness",
    [
        # The rows 1 and 2 are evaluated; row 0 has only a prediction.
        (TellRule.ALL_ROWS, [[0.0], [1.0], [2.0]], [0.0, 11.0, 12.0]),
        (TellRule.EVALUATED_ONLY, [[1.0], [2.0]], [11.0, 12.0]),
    ],
)
def test_tell_rule_decides_about_rows_with_only_a_prediction(
    tell: TellRule, candidates: list[list[float]], fitness: list[float]
) -> None:
    optimizer = RecordingOptimizer(batch_size=3)
    build_with(
        NegatingSurrogate(),
        problem=FunctionProblem(lambda candidate: 10 + candidate[0]),
        optimizer=optimizer,
        strategy=PredictingStrategy(2, tell),
        evaluation_budget=7,
    ).run(InMemoryRunWriter())
    told_candidates, told_fitness = optimizer.told[1]
    assert told_candidates.tolist() == candidates
    assert told_fitness.tolist() == fitness
    assert not told_candidates.flags.writeable
    assert not told_fitness.flags.writeable


def test_surrogate_is_fitted_to_all_measurements_before_it_predicts() -> None:
    model = MeanSurrogate()
    strategy = PredictingStrategy(3)
    writer = InMemoryRunWriter()
    algorithm = build_with(model, strategy=strategy, evaluation_budget=11)
    algorithm.run(writer)
    assert [len(X) for X, _ in model.fits] == [5, 8]
    for view, (_, fitness) in zip(strategy.views, model.fits, strict=True):
        assert view.predictions is not None
        assert view.predictions.tolist() == [fitness.mean()] * 3
    assert [(r.iteration, r.update_index) for r in writer.surrogate_updates] == [
        (2, 0),
        (3, 1),
    ]
    assert algorithm.status.surrogate_fits == SurrogateFits(2, 0, 0)
    assert algorithm.status.surrogate_seconds is not None


def test_generations_can_receive_only_predictions() -> None:
    model, optimizer = NegatingSurrogate(), RecordingOptimizer(batch_size=3)
    strategy = PredictingStrategy(2, prediction_generations=2, limit=2)
    writer = InMemoryRunWriter()
    algorithm = build_with(
        model, optimizer=optimizer, strategy=strategy, evaluation_budget=9
    )
    algorithm.run(writer)
    assert [(view.iteration, view.generation) for view in strategy.views] == [
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 1),
        (3, 2),
        (3, 3),
    ]
    assert len(model.fits) == 2
    assert [r.iteration for r in writer.measurements[5:]] == [2, 2, 3, 3]
    assert algorithm.status.completed_iterations == 3
    candidates, fitness = optimizer.told[1]
    assert candidates.tolist() == [[0.0], [1.0], [2.0]]
    assert fitness.tolist() == [0.0, -1.0, -2.0]
    assert [len(told) for told, _ in optimizer.told[1:]] == [3, 3, 2, 3, 3, 2]


def test_strategy_cannot_exceed_its_limit_of_prediction_generations() -> None:
    optimizer = RecordingOptimizer(batch_size=3)
    strategy = PredictingStrategy(2, prediction_generations=2, limit=1)
    algorithm = build_with(MeanSurrogate(), optimizer=optimizer, strategy=strategy)
    with pytest.raises(ContractError, match="selected nothing in 2 generations"):
        algorithm.run(InMemoryRunWriter())
    assert algorithm.status.objective_evaluations == len(DESIGN)
    assert len(optimizer.told) == 2


@pytest.mark.parametrize(
    "rows,tell",
    [
        ([], TellRule.EVALUATED_ONLY),
        ([0], TellRule.EVALUATED_ONLY),
        ([0], TellRule.ALL_ROWS),
        ([0, 1, 2], TellRule.ALL_ROWS),
        ([1, 1], TellRule.ALL_ROWS),
    ],
)
def test_selection_from_predicted_rows_is_checked_too(
    rows: list[int], tell: TellRule
) -> None:
    strategy = FixedStrategy(np.array(rows, dtype=np.int64), 2, tell)
    algorithm = build_with(MeanSurrogate(), strategy=strategy)
    with pytest.raises(ContractError, match="the strategy selected"):
        algorithm.run(InMemoryRunWriter())
    assert algorithm.status.objective_evaluations == len(DESIGN)


def test_every_prediction_is_saved_with_its_evaluation() -> None:
    writer = InMemoryRunWriter()
    strategy = PredictingStrategy(2, prediction_generations=1, limit=1)
    build_with(NegatingSurrogate(), strategy=strategy, evaluation_budget=9).run(writer)
    assert [
        (r.iteration, r.generation, r.position, r.surrogate_update_index)
        for r in writer.predicted
    ] == [
        (iteration, generation, position, iteration - 2)
        for iteration in (2, 3)
        for generation in (1, 2)
        for position in (0, 1, 2)
    ]
    assert [r.prediction_id for r in writer.predicted] == list(range(1, 13))
    for record in writer.predicted:
        assert record.candidate.tolist() == [record.position]
        assert record.predicted_fitness == -record.position
        assert record.predicted_score is None
    # The rows 1 and 2 of the second generation are evaluated in both iterations.
    nothing = [None, None, None]
    assert [r.evaluation_id for r in writer.predicted] == [
        *nothing,
        *(None, 6, 7),
        *nothing,
        *(None, 8, 9),
    ]


@pytest.mark.parametrize(
    "rows,evaluation_ids", [([0, 1], [6, 7, None]), ([1], [None, 6, None])]
)
def test_equal_candidates_keep_their_own_evaluations(
    rows: list[int], evaluation_ids: list[int | None]
) -> None:
    optimizer: Any = RecordingOptimizer(batch_size=3)
    optimizer.ask = lambda: [[2.0], [2.0], [2.0]]
    strategy = FixedStrategy(rows, len(rows), TellRule.EVALUATED_ONLY)
    writer = InMemoryRunWriter()
    build_with(
        MeanSurrogate(),
        optimizer=optimizer,
        strategy=strategy,
        evaluation_budget=len(DESIGN) + len(rows),
    ).run(writer)
    assert [r.evaluation_id for r in writer.predicted] == evaluation_ids


def test_predictions_are_saved_before_the_optimizer_is_told() -> None:
    optimizer: Any = RecordingOptimizer(batch_size=3)
    writer = InMemoryRunWriter()
    saved: list[int] = []
    optimizer.tell = lambda *told: saved.append(len(writer.predicted))
    build_with(
        MeanSurrogate(),
        optimizer=optimizer,
        strategy=PredictingStrategy(2),
        evaluation_budget=9,
    ).run(writer)
    assert saved == [0, 3, 6]


def test_failed_evaluation_keeps_the_predictions_of_its_iteration() -> None:
    def fails_for_one(candidate: Any) -> float:
        if candidate[0] == 2.0:
            raise RuntimeError("it is broken")
        return float(candidate[0])

    writer = InMemoryRunWriter()
    algorithm = build_with(
        MeanSurrogate(),
        problem=FunctionProblem(fails_for_one),
        optimizer=RecordingOptimizer(batch_size=5),
        strategy=FixedStrategy([1, 2, 3], 3, TellRule.EVALUATED_ONLY),
    )
    with pytest.raises(ObjectiveError):
        algorithm.run(writer)
    assert [r.evaluation_id for r in writer.predicted] == [None, 6, None, 7, None]


def test_failure_between_generations_keeps_the_predictions_made_so_far() -> None:
    writer = InMemoryRunWriter()
    strategy = PredictingStrategy(2, prediction_generations=2, limit=1)
    with pytest.raises(ContractError, match="selected nothing"):
        build_with(MeanSurrogate(), strategy=strategy).run(writer)
    assert [r.generation for r in writer.predicted] == [1, 1, 1, 2, 2, 2]
    assert {r.evaluation_id for r in writer.predicted} == {None}


def test_predictions_that_cannot_be_saved_do_not_hide_the_first_error() -> None:
    class FullDisk(InMemoryRunWriter):
        def predictions(self, records: object) -> None:
            raise OutputError(IssueCode.OUTPUT_ERROR, "the disk is full")

    strategy = PredictingStrategy(2, prediction_generations=1)
    with pytest.raises(ContractError, match="selected nothing") as caught:
        build_with(MeanSurrogate(), strategy=strategy).run(FullDisk())
    assert len(caught.value.__notes__) == 1
    assert "the disk is full" in caught.value.__notes__[0]
