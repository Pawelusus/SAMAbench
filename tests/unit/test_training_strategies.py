from typing import Any

import pytest

from samabench.core.constants import SurrogateUpdateReason
from samabench.core.training import TrainingState, UpdateDecision
from samabench.registry.builtins import training_strategies


@pytest.mark.parametrize(
    "due,reason", [(True, None), (False, SurrogateUpdateReason.PERIODIC)]
)
def test_decision_has_a_reason_exactly_if_a_fit_is_due(
    due: bool, reason: SurrogateUpdateReason | None
) -> None:
    with pytest.raises(ValueError, match="reason"):
        UpdateDecision(due, reason)


def later_fit(
    name: str, *, measurements: int, iterations: int, **parameters: Any
) -> Any:
    """Ask for a second fit, so long after the first, and return the reason for it."""
    strategy = training_strategies.create(name, parameters)
    state = TrainingState(10, 50, measurements, iterations, 1, True, 0)
    return strategy.decide(state).reason


def test_every_iteration_waits_only_for_new_measurements() -> None:
    assert later_fit("every_iteration", measurements=1, iterations=1) == (
        "every_iteration"
    )
    assert later_fit("every_iteration", measurements=0, iterations=1) is None
