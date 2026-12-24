import numpy as np

from samabench.core.archive_view import ArchiveView
from samabench.core.constants import TellRule
from samabench.core.strategy import GenerationView, OptimizerDeclarations, RunState
from samabench.strategies.baseline import create_baseline

ARCHIVE = ArchiveView(np.zeros((2, 2)), np.zeros(2), np.array([1, 2]))


def test_baseline_evaluates_as_many_rows_as_each_generation_has() -> None:
    declarations = OptimizerDeclarations(
        batch_size=4, rows_per_ask=6, group_quota_total=None
    )
    state = RunState(
        iteration=2,
        remaining_budget=50,
        declarations=declarations,
        archive_view=ARCHIVE,
    )
    assert create_baseline().required_evaluations(state) == 6


def test_baseline_selects_and_tells_every_row() -> None:
    view = GenerationView(
        iteration=2,
        generation=1,
        rows=np.zeros((3, 2)),
        predictions=None,
        groups=None,
        remaining_budget=50,
        archive_view=ARCHIVE,
    )
    selection = create_baseline().select(view)
    assert selection.evaluate.tolist() == [0, 1, 2]
    assert selection.tell is TellRule.ALL_ROWS
