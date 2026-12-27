import numpy as np
import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.problems.sphere import Sphere
from samabench.registry.builtins import problems


def test_value_is_the_sum_of_squares() -> None:
    rows = np.array([[0.0, 0.0], [3.0, -4.0], [0.5, 1.0]])
    assert Sphere(2).evaluate_batch(rows) == (0.0, 25.0, 1.25)


def test_default_space_has_the_same_bounds_in_every_dimension() -> None:
    space = Sphere(3).default_space
    assert space.name == "continuous_space"
    assert space.parameters == {"lower": [-5.0] * 3, "upper": [5.0] * 3}


def test_dimension_has_to_be_positive() -> None:
    assert problems.create("sphere", {"dimension": 1}).dimension == 1
    with pytest.raises(ComponentError) as caught:
        problems.create("sphere", {"dimension": 0})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
