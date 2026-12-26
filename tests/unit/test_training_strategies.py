from typing import Any

import pytest

from samabench.core.constants import SurrogateUpdateReason
from samabench.core.training import TrainingState, UpdateDecision
from samabench.errors import ComponentError, IssueCode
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


def test_periodic_evaluations_counts_new_measurements() -> None:
    reasons = [
        later_fit("periodic_evaluations", every=10, measurements=count, iterations=9)
        for count in (9, 10, 11)
    ]
    assert reasons == [None, "periodic", "periodic"]


def test_periodic_iterations_counts_iterations_with_new_measurements() -> None:
    def reason(iterations: int, measurements: int = 40) -> Any:
        return later_fit(
            "periodic_iterations",
            every=5,
            measurements=measurements,
            iterations=iterations,
        )

    assert [reason(count) for count in (4, 5, 6)] == [None, "periodic", "periodic"]
    assert reason(5, measurements=0) is None


@pytest.mark.parametrize("name", ["periodic_evaluations", "periodic_iterations"])
def test_period_below_one_is_refused(name: str) -> None:
    with pytest.raises(ComponentError, match="at least 1") as caught:
        training_strategies.create(name, {"every": 0})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
