import numpy as np
import pytest

from samabench.core.archive_management import TrainingData
from samabench.errors import ContractError


def test_training_data_is_a_read_only_copy() -> None:
    X = np.array([[1.0], [2.0]])
    data = TrainingData(X, np.array([3.0, 4.0]), np.array([1, 2]))
    X[0] = 9
    assert data.X.tolist() == [[1.0], [2.0]]
    for array in (data.X, data.fitness, data.evaluation_ids):
        assert not array.flags.writeable


@pytest.mark.parametrize(
    "fitness,ids,message",
    [
        ([1.0], [1, 2], "the selected fitness has shape"),
        ([1.0, 2.0], [1], "the selected numbers has shape"),
        ([1.0, 2.0], [3, 3], "selected twice"),
    ],
)
def test_training_data_that_does_not_fit_together_is_refused(
    fitness: list[float], ids: list[int], message: str
) -> None:
    with pytest.raises(ContractError, match=message):
        TrainingData(np.zeros((2, 1)), np.array(fitness), np.array(ids))
