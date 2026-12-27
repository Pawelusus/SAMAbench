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


def individual_based(evaluations: int) -> ModelManagementStrategy:
    parameters = {"evaluations_per_iteration": evaluations}
    return strategies.create("individual_based", parameters)


@pytest.mark.parametrize(
    "predictions,selected",
    [
        ([4.0, -1.0, 3.0, 2.0], [1, 3]),
        ([5.0, 5.0, 1.0, 5.0], [0, 2]),
        ([7.0, 7.0, 7.0, 7.0], [0, 1]),
    ],
)
def test_rows_with_the_lowest_predictions_are_selected(
    predictions: list[float], selected: list[int]
) -> None:
    view = GenerationView(
        iteration=2,
        generation=1,
        rows=np.zeros((4, 2)),
        predictions=np.array(predictions),
        groups=None,
        remaining_budget=50,
        archive_view=ARCHIVE,
    )
    selection = individual_based(2).select(view)
    assert sorted(selection.evaluate.tolist()) == selected
    assert selection.tell is TellRule.ALL_ROWS


def test_more_evaluations_than_candidates_are_refused() -> None:
    strategy = individual_based(4)
    strategy.check(OptimizerDeclarations(4, 4, None))
    with pytest.raises(ConfigurationError, match="evaluates 4 .* only 3") as caught:
        strategy.check(OptimizerDeclarations(3, 3, None))
    assert caught.value.code is IssueCode.INCOMPATIBLE_COMPONENTS


def test_iteration_without_an_evaluation_is_refused() -> None:
    with pytest.raises(ComponentError, match="at least 1") as caught:
        individual_based(0)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
