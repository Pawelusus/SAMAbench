import numpy as np

from samabench.optimizers.random_search import RandomSearch
from samabench.spaces.continuous_space import ContinuousSpace

SPACE = ContinuousSpace([0.0, 0.0], [1.0, 10.0])


def random_search() -> RandomSearch:
    return RandomSearch(SPACE, np.random.default_rng(1), batch_size=3)


def test_any_number_of_candidates_can_be_asked_for() -> None:
    optimizer = random_search()
    assert optimizer.ask().shape == (3, 2)
    assert optimizer.accepts_ask_count(7)
    assert optimizer.ask(7).shape == (7, 2)
    assert not optimizer.accepts_ask_count(0)


def test_told_fitness_changes_nothing_but_the_count() -> None:
    told, untold = random_search(), random_search()
    told.tell(np.array([[0.5, 5.0]]), np.array([1.0]))
    assert np.array_equal(told.ask(), untold.ask())
    assert told.diagnostics()["evaluations_seen"] == 1
