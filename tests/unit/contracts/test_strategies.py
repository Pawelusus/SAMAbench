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
from samabench.registry.builtins import strategies
from tests.unit.contracts.checks import (
    build,
    check_file_names,
    every_component,
    example_space,
)

EVERY_STRATEGY = pytest.mark.parametrize("name", every_component(strategies))
ARCHIVE = ArchiveView(np.zeros((2, 2)), np.zeros(2), np.array([1, 2]))


def build_both(name: str) -> tuple[ModelManagementStrategy, OptimizerDeclarations]:
    """Build a strategy from its example, and an optimizer's declarations for it."""
    strategy = build(strategies, name, example_space())
    count, _ = strategy.ask_count(4)
    return strategy, OptimizerDeclarations(4, count or 4, None)


def test_every_file_registers_one_strategy_under_its_own_name() -> None:
    check_file_names(strategies)


@EVERY_STRATEGY
def test_strategy_accepts_an_optimizer_that_can_do_what_it_asks(name: str) -> None:
    strategy, declarations = build_both(name)
    assert strategy.identity == name
    strategy.check(declarations)


@EVERY_STRATEGY
def test_strategy_selects_as_many_different_rows_as_it_requires(name: str) -> None:
    strategy, declarations = build_both(name)
    count = declarations.rows_per_ask
    required = strategy.required_evaluations(RunState(2, 50, declarations, ARCHIVE))
    predictions = np.arange(count, 0.0, -1) if strategy.uses_surrogate else None
    # Earlier generations may receive only predictions, but not this one.
    last = strategy.max_prediction_generations + 1
    selection = strategy.select(
        GenerationView(2, last, np.zeros((count, 2)), predictions, None, 50, ARCHIVE)
    )
    assert required >= 1
    assert len(set(selection.evaluate.tolist())) == len(selection.evaluate) == required
    assert set(selection.evaluate.tolist()) <= set(range(count))
    if predictions is None and selection.tell is TellRule.ALL_ROWS:
        assert required == count  # nothing else is known about the other rows
