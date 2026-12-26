import numpy as np
import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.initial_designs.latin_hypercube import create_latin_hypercube
from samabench.registry.builtins import initial_designs
from samabench.spaces.continuous_space import ContinuousSpace

SPACE = ContinuousSpace([0.0, -1.0, 5.0], [10.0, 1.0, 6.0])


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


def test_latin_hypercube_uses_every_part_of_each_range_once() -> None:
    points = SPACE.to_features(create_latin_hypercube(size=10, seed=7).generate(SPACE))
    for column in points.T:
        assert sorted((column * 10).astype(int)) == list(range(10))
