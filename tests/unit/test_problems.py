import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import problems


@pytest.mark.parametrize("name", ["sphere", "rastrigin", "ackley"])
def test_dimension_has_to_be_positive(name: str) -> None:
    assert problems.create(name, {"dimension": 1}).dimension == 1
    with pytest.raises(ComponentError, match="at least 1") as caught:
        problems.create(name, {"dimension": 0})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
