from typing import Any

import numpy as np
import pytest

from samabench.core.archive_view import ArchiveView
from samabench.core.constants import TellRule
from samabench.core.strategy import (
    GenerationView,
    ModelManagementStrategy,
    OptimizerDeclarations,
)
from samabench.errors import ComponentError, ConfigurationError, IssueCode
from samabench.registry.builtins import strategies

ARCHIVE = ArchiveView(np.zeros((2, 2)), np.zeros(2), np.array([1, 2]))


def preselection(**parameters: Any) -> ModelManagementStrategy:
    """Build one that evaluates 2 of 3 times as many candidates as usual."""
    defaults = {"screening_factor": 3, "evaluations_per_iteration": 2}
    return strategies.create("preselection", defaults | parameters)


def selected(strategy: ModelManagementStrategy, predictions: list[float]) -> list[int]:
    """Let a strategy select from candidates with these predictions."""
    view = GenerationView(
        iteration=2,
        generation=1,
        rows=np.zeros((len(predictions), 2)),
        predictions=np.array(predictions),
        groups=None,
        remaining_budget=50,
        archive_view=ARCHIVE,
    )
    selection = strategy.select(view)
    # The optimizer never sees a prediction.
    assert selection.tell is TellRule.EVALUATED_ONLY
    return sorted(selection.evaluate.tolist())


def test_optimizer_has_to_propose_several_times_as_many_candidates() -> None:
    assert preselection(screening_factor=3).ask_count(10) == (30, True)


@pytest.mark.parametrize(
    "predictions,expected",
    [
        ([4.0, 3.0, 9.0, -1.0, 5.0, 8.0], [1, 3]),
        ([5.0, 5.0, 1.0, 5.0, 5.0, 5.0], [0, 2]),
    ],
)
def test_best_predictions_are_selected(
    predictions: list[float], expected: list[int]
) -> None:
    assert selected(preselection(), predictions) == expected


def test_more_evaluations_than_candidates_are_refused() -> None:
    strategy = preselection(evaluations_per_iteration=6)
    strategy.check(OptimizerDeclarations(2, 6, None))
    with pytest.raises(ConfigurationError, match="evaluates 6 .* only 3") as caught:
        strategy.check(OptimizerDeclarations(1, 3, None))
    assert caught.value.code is IssueCode.INCOMPATIBLE_COMPONENTS


@pytest.mark.parametrize("name", ["screening_factor", "evaluations_per_iteration"])
def test_number_below_one_is_refused(name: str) -> None:
    with pytest.raises(ComponentError, match=f"{name} must be at least 1") as caught:
        preselection(**{name: 0})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
