from typing import Any

import numpy as np
import pytest

from samabench.core.archive_management import TrainingData
from samabench.core.archive_view import ArchiveView
from samabench.errors import ComponentError, ContractError, IssueCode
from samabench.registry.builtins import archive_managements, spaces


def selected(
    name: str, reference: list[list[float]] | None = None, **parameters: Any
) -> list[int]:
    """Let a rule select from five measurements, and return their numbers.

    The candidates are 0, 1, 2, 3 and 4, with the fitness values 5, 1, 4, 2 and 3.
    """
    view = ArchiveView(
        np.arange(5.0)[:, None], np.array([5.0, 1.0, 4.0, 2.0, 3.0]), np.arange(1, 6)
    )
    space = spaces.create("continuous_space", {"lower": [0], "upper": [4]})
    rule = archive_managements.create(name, parameters)
    rows = None if reference is None else np.array(reference)
    ids: list[int] = rule.select(
        view, space=space, reference=rows
    ).evaluation_ids.tolist()
    return ids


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


def test_all_measurements_selects_everything_in_order() -> None:
    assert selected("all_measurements") == [1, 2, 3, 4, 5]


def test_most_recent_selects_the_newest() -> None:
    assert selected("most_recent", max_size=2) == [4, 5]


def test_best_measured_selects_the_lowest_fitness_values() -> None:
    assert selected("best_measured", max_size=2) == [2, 4]


def test_nearest_to_candidates_selects_the_closest_to_any_candidate() -> None:
    near = [[0.1], [3.2]]
    assert selected("nearest_to_candidates", near, max_size=2) == [1, 4]
    assert selected("nearest_to_candidates", near, max_size=3) == [1, 4, 5]


@pytest.mark.parametrize("reference", [None, []])
def test_nearest_to_candidates_needs_candidates(
    reference: list[list[float]] | None,
) -> None:
    with pytest.raises(ValueError, match="no candidates"):
        selected("nearest_to_candidates", reference, max_size=2)


@pytest.mark.parametrize(
    "name", ["most_recent", "best_measured", "nearest_to_candidates"]
)
def test_size_below_one_is_refused(name: str) -> None:
    with pytest.raises(ComponentError, match="at least 1") as caught:
        archive_managements.create(name, {"max_size": 0})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
