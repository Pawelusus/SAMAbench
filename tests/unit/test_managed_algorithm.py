import math
from typing import Any

import pytest

from samabench.core.constants import ObjectiveDirection
from samabench.core.strategy import OptimizerDeclarations
from samabench.errors import (
    ComponentError,
    ContractError,
    IssueCode,
    ObjectiveError,
    OutputError,
)
from samabench.managed.managed_algorithm import ManagedAlgorithm
from samabench.spaces.continuous_space import ContinuousSpace
from tests.doubles import (
    FixedDesign,
    FunctionProblem,
    InMemoryRunWriter,
    RecordingOptimizer,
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
        "evaluation_budget": 12,
        **changes,
    }
    size = parts["optimizer"].batch_size
    parts.setdefault("declarations", OptimizerDeclarations(size, size, None))
    return ManagedAlgorithm(**parts)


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
    ],
)
def test_error_in_a_component_is_a_component_error(
    part: str, method: str, name: str, evaluations: int, completed: int
) -> None:
    component: Any = {
        "initial_design": FixedDesign(DESIGN),
        "space": ContinuousSpace([-5.0], [5.0]),
        "optimizer": RecordingOptimizer(batch_size=3),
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
