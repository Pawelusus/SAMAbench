import numpy as np
import pytest

from samabench.core.archive_view import ArchiveView
from samabench.core.constants import TellRule
from samabench.core.strategy import GenerationView, ModelManagementStrategy
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import strategies

ARCHIVE = ArchiveView(np.zeros((2, 2)), np.zeros(2), np.array([1, 2]))


def generation_based(every: int) -> ModelManagementStrategy:
    return strategies.create("generation_based", {"controlled_every": every})


@pytest.mark.parametrize(
    "every,selected", [(1, [[0, 1, 2, 3]]), (3, [[], [], [0, 1, 2, 3]])]
)
def test_only_the_last_generation_of_an_iteration_is_evaluated(
    every: int, selected: list[list[int]]
) -> None:
    strategy = generation_based(every)
    assert strategy.max_prediction_generations == every - 1
    for generation, rows in enumerate(selected, start=1):
        selection = strategy.select(
            GenerationView(
                iteration=2,
                generation=generation,
                rows=np.zeros((4, 2)),
                predictions=np.zeros(4),
                groups=None,
                remaining_budget=50,
                archive_view=ARCHIVE,
            )
        )
        assert selection.evaluate.tolist() == rows
        assert selection.tell is TellRule.ALL_ROWS


def test_number_below_one_is_refused() -> None:
    with pytest.raises(ComponentError, match="at least 1") as caught:
        generation_based(0)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
