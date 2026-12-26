import pytest

from samabench.core.constants import SurrogateUpdateReason
from samabench.core.training import UpdateDecision


@pytest.mark.parametrize(
    "due,reason", [(True, None), (False, SurrogateUpdateReason.PERIODIC)]
)
def test_decision_has_a_reason_exactly_if_a_fit_is_due(
    due: bool, reason: SurrogateUpdateReason | None
) -> None:
    with pytest.raises(ValueError, match="reason"):
        UpdateDecision(due, reason)
