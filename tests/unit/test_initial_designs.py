import numpy as np
import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import initial_designs


def refusal(name: str, size: int) -> ComponentError:
    with pytest.raises(ComponentError) as caught:
        initial_designs.create(
            name, {"size": size}, rng=np.random.default_rng(7), seed=7
        )
    return caught.value


@pytest.mark.parametrize("name", ["uniform", "latin_hypercube", "sobol"])
@pytest.mark.parametrize("size", [0, -4])
def test_design_without_points_is_refused(name: str, size: int) -> None:
    assert refusal(name, size).code is IssueCode.INVALID_COMPONENT_PARAMETERS


@pytest.mark.parametrize("size", [3, 12, 100])
def test_sobol_size_must_be_a_power_of_two(size: int) -> None:
    error = refusal("sobol", size)
    assert error.code is IssueCode.INVALID_COMPONENT_PARAMETERS
    assert "power of two" in str(error)
