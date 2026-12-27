from typing import Any

import numpy as np
import pytest

from samabench.core.archive_view import ArchiveView
from samabench.core.constants import TellRule
from samabench.core.strategy import (
    GenerationView,
    ModelManagementStrategy,
    OptimizerDeclarations,
    RunState,
)
from samabench.errors import ComponentError, ConfigurationError, IssueCode
from samabench.registry.builtins import strategies

ARCHIVE = ArchiveView(np.zeros((2, 2)), np.zeros(2), np.array([1, 2]))


def preselection(selection: str, **parameters: Any) -> ModelManagementStrategy:
    """Build one that asks for 3 times as many candidates as usual."""
    parameters = {"screening_factor": 3, "selection": selection} | parameters
    return strategies.create("preselection", parameters)


def selected(
    strategy: ModelManagementStrategy,
    predictions: list[float],
    groups: tuple[list[int], list[int]] = ([], []),
) -> list[int]:
    """Let a strategy select from candidates with these predictions and groups."""
    numbers, quotas = (np.array(values, dtype=np.int64) for values in groups)
    view = GenerationView(
        iteration=2,
        generation=1,
        rows=np.zeros((len(predictions), 2)),
        predictions=np.array(predictions),
        groups=(numbers, quotas),
        remaining_budget=50,
        archive_view=ARCHIVE,
    )
    selection = strategy.select(view)
    # The optimizer never sees a prediction.
    assert selection.tell is TellRule.EVALUATED_ONLY
    return sorted(selection.evaluate.tolist())


def test_optimizer_has_to_propose_several_times_as_many_candidates() -> None:
    assert preselection("per_group", screening_factor=3).ask_count(10) == (30, True)


@pytest.mark.parametrize(
    "predictions,expected",
    [
        ([4.0, 3.0, 9.0, -1.0, 5.0, 8.0], [1, 3]),
        ([5.0, 5.0, 1.0, 5.0, 5.0, 5.0], [0, 2]),
    ],
)
def test_best_of_all_candidates_are_selected(
    predictions: list[float], expected: list[int]
) -> None:
    strategy = preselection("global", evaluations_per_iteration=2)
    assert selected(strategy, predictions) == expected


@pytest.mark.parametrize(
    "predictions,groups,expected",
    [
        # Group 0 has the best predictions, but only two of them count.
        ([1.0, 4.0, 3.0, 2.0, 9.0, 8.0], ([0, 0, 0, 0, 1, 1], [2, 1]), [0, 3, 5]),
        # The rows of a group need not follow each other.
        ([9.0, 1.0, 8.0, 2.0, 7.0, 3.0], ([0, 1, 0, 1, 0, 1], [1, 2]), [1, 3, 4]),
        ([5.0, 5.0, 5.0, 5.0, 5.0, 5.0], ([1, 1, 1, 0, 0, 0], [2, 1]), [0, 3, 4]),
    ],
)
def test_best_of_each_group_are_selected(
    predictions: list[float], groups: tuple[list[int], list[int]], expected: list[int]
) -> None:
    assert selected(preselection("per_group"), predictions, groups) == expected


def test_groups_decide_the_number_of_evaluations() -> None:
    declarations = OptimizerDeclarations(4, 12, 5)
    state = RunState(2, 50, declarations, ARCHIVE)
    assert preselection("per_group").required_evaluations(state) == 5


def test_optimizer_without_groups_is_refused() -> None:
    strategy = preselection("per_group")
    strategy.check(OptimizerDeclarations(4, 12, 5))
    with pytest.raises(ConfigurationError, match="does not group") as caught:
        strategy.check(OptimizerDeclarations(4, 12, None))
    assert caught.value.code is IssueCode.INCOMPATIBLE_COMPONENTS


def test_more_evaluations_than_candidates_are_refused() -> None:
    strategy = preselection("global", evaluations_per_iteration=6)
    strategy.check(OptimizerDeclarations(2, 6, None))
    with pytest.raises(ConfigurationError, match="evaluates 6 .* only 3") as caught:
        strategy.check(OptimizerDeclarations(1, 3, None))
    assert caught.value.code is IssueCode.INCOMPATIBLE_COMPONENTS


@pytest.mark.parametrize(
    "selection,parameters,message",
    [
        ("per_group", {"screening_factor": 0}, "screening_factor must be at least 1"),
        ("global", {"evaluations_per_iteration": 0}, "must be at least 1"),
        ("global", {}, "is needed for the selection 'global'"),
        ("per_group", {"evaluations_per_iteration": 2}, "cannot be set"),
    ],
)
def test_wrong_parameters_are_refused(
    selection: str, parameters: dict[str, int], message: str
) -> None:
    with pytest.raises(ComponentError, match=message) as caught:
        preselection(selection, **parameters)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
