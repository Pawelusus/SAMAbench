import math

import numpy as np
import pytest

from samabench.archive.measured import MeasuredArchive
from samabench.core.arrays import FloatVector, float_vector
from samabench.core.constants import ObjectiveDirection
from samabench.errors import ContractError, IssueCode


def candidate(*values: float) -> FloatVector:
    return float_vector(values, "the candidate")


def test_measurements_are_numbered_in_the_order_they_are_made() -> None:
    archive = MeasuredArchive(ObjectiveDirection.MINIMIZE)
    archive.append(1, 0, candidate(1.0, 2.0), 5.0)
    archive.append(1, 2, candidate(3.0, 4.0), 6.0)  # position 1 failed
    last = archive.append(2, 0, candidate(5.0, 6.0), 4.0)
    assert [r.evaluation_id for r in archive.records] == [1, 2, 3]
    assert [(r.iteration, r.batch_position) for r in archive.records] == [
        (1, 0),
        (1, 2),
        (2, 0),
    ]
    assert archive.records[-1] is last
    assert np.array_equal(last.candidate, [5.0, 6.0])


@pytest.mark.parametrize(
    "direction,fitness,best",
    [(ObjectiveDirection.MINIMIZE, 3.0, 2), (ObjectiveDirection.MAXIMIZE, -3.0, 1)],
)
def test_low_fitness_is_better_in_both_directions(
    direction: ObjectiveDirection, fitness: float, best: int
) -> None:
    archive = MeasuredArchive(direction)
    first = archive.append(1, 0, candidate(1.0), 3.0)
    archive.append(1, 1, candidate(2.0), 1.0)
    assert (first.objective, first.fitness) == (3.0, fitness)
    assert archive.best is not None
    assert archive.best.evaluation_id == best


@pytest.mark.parametrize(
    "row,value",
    [
        (candidate(1.0), math.nan),
        (candidate(1.0), True),
        (candidate(math.inf), 1.0),
        (candidate(), 1.0),
        (np.array([1.0]), 1.0),
    ],
)
def test_invalid_measurement_is_not_stored(row: FloatVector, value: float) -> None:
    archive = MeasuredArchive(ObjectiveDirection.MINIMIZE)
    with pytest.raises(ContractError) as caught:
        archive.append(1, 0, row, value)
    assert caught.value.code is IssueCode.INTERNAL_CONTRACT_ERROR
    assert archive.count == 0


def test_view_holds_every_measurement_made_so_far() -> None:
    archive = MeasuredArchive(ObjectiveDirection.MAXIMIZE)
    archive.append(1, 0, candidate(1.0, 2.0), 5.0)
    archive.append(1, 1, candidate(3.0, 4.0), 6.0)
    view = archive.view()
    archive.append(2, 0, candidate(5.0, 6.0), 7.0)
    assert view.X.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert view.fitness.tolist() == [-5.0, -6.0]
    assert view.evaluation_ids.tolist() == [1, 2]
