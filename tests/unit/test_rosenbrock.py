import numpy as np
import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.problems.rosenbrock import Rosenbrock
from samabench.registry.builtins import problems


def test_value_compares_each_variable_with_the_one_before_it() -> None:
    rows = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 6.0]])
    assert Rosenbrock(3).evaluate_batch(rows) == (0, 2, 501)


def test_at_least_two_variables_are_needed() -> None:
    # With a single one, every candidate would get the best value 0.
    assert problems.create("rosenbrock", {"dimension": 2}).dimension == 2
    with pytest.raises(ComponentError) as caught:
        problems.create("rosenbrock", {"dimension": 1})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
