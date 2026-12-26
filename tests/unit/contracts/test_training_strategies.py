import pytest

from samabench.core.constants import SurrogateUpdateReason
from samabench.core.training import TrainingState
from samabench.registry.builtins import training_strategies
from tests.unit.contracts.checks import (
    build,
    check_file_names,
    every_component,
    example_space,
)

EVERY_STRATEGY = pytest.mark.parametrize("name", every_component(training_strategies))


def test_every_file_registers_one_strategy_under_its_own_name() -> None:
    check_file_names(training_strategies)


@EVERY_STRATEGY
def test_first_fit_is_always_due(name: str) -> None:
    strategy = build(training_strategies, name, example_space())
    decision = strategy.decide(TrainingState(1, 20, 20, 1, 0, False, 0))
    assert decision.reason is SurrogateUpdateReason.INITIALIZATION


@EVERY_STRATEGY
def test_asking_again_gives_the_same_decision(name: str) -> None:
    """A skipped fit is tried again, so asking must not use up a due fit."""
    strategy = build(training_strategies, name, example_space())
    state = TrainingState(90, 200, 100, 50, 3, True, 0)
    assert strategy.decide(state) == strategy.decide(state)
