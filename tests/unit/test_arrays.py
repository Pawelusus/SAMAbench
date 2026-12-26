import numpy as np
import pytest

from samabench.core.arrays import float_matrix, float_vector, int_vector
from samabench.errors import ContractError, IssueCode


@pytest.mark.parametrize(
    "value",
    [
        [[1.0, 2.0], [3.0]],
        [["1", "2"]],
        [[True, False]],
        [[None, 1.0]],
        [[1 + 2j, 0]],
        "text",
        None,
        [1.0, 2.0],
        [[1.0, 2.0, 3.0]],
        [[1.0, 2.0], [3.0, 4.0]],
    ],
)
def test_value_that_is_not_the_expected_matrix_is_refused(value: object) -> None:
    with pytest.raises(ContractError, match="the proposal") as caught:
        float_matrix(value, "the proposal", rows=1, columns=2)
    assert caught.value.code is IssueCode.INTERNAL_CONTRACT_ERROR


def test_matrix_is_an_independent_read_only_copy() -> None:
    source = np.array([[1.0, 2.0]])
    matrix = float_matrix(source, "the proposal")
    source[0, 0] = 5.0
    assert matrix.tolist() == [[1.0, 2.0]]
    with pytest.raises(ValueError, match="read-only"):
        matrix[0, 0] = 3.0


def test_vector_accepts_integers_and_checks_its_size() -> None:
    vector = float_vector((1, 2), "the fitness", size=2)
    assert vector.dtype == np.float64
    assert vector.tolist() == [1.0, 2.0]
    with pytest.raises(ContractError):
        float_vector((1, 2), "the fitness", size=3)


def test_whole_numbers_become_an_independent_read_only_vector() -> None:
    source = np.array([2, 0], dtype=np.int32)
    vector = int_vector(source, "the positions", size=2)
    source[0] = 7
    assert vector.dtype == np.int64
    assert vector.tolist() == [2, 0]
    assert not vector.flags.writeable


@pytest.mark.parametrize("value", [[1.0, 2.0], [True, False], [[1, 2]], [1, 2, 3]])
def test_value_that_is_not_the_expected_whole_numbers_is_refused(value: object) -> None:
    with pytest.raises(ContractError, match="the positions"):
        int_vector(value, "the positions", size=2)
