import numpy as np
import pytest

from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import spaces
from tests.unit.contracts.checks import check_file_names, every_component

EVERY_SPACE = pytest.mark.parametrize("name", every_component(spaces))


def build(name: str) -> SearchSpace:
    return spaces.create(name, spaces.registration(name).example)


def test_every_file_registers_one_space_under_its_own_name() -> None:
    check_file_names(spaces)


@EVERY_SPACE
def test_samples_are_inside_and_repeatable(name: str) -> None:
    space = build(name)
    samples = space.sample(np.random.default_rng(1), 20)
    assert samples.shape == (20, space.dimension)
    assert space.contains(samples).tolist() == [True] * 20
    assert np.array_equal(samples, space.sample(np.random.default_rng(1), 20))


@EVERY_SPACE
def test_impossible_candidates_are_outside(name: str) -> None:
    space = build(name)
    assert not space.contains(np.full((2, space.dimension), np.nan)).any()
    assert not space.contains(np.zeros((2, space.dimension + 1))).any()


@EVERY_SPACE
def test_repair_moves_only_what_is_outside(name: str) -> None:
    space = build(name)
    samples = space.sample(np.random.default_rng(1), 20)
    assert np.array_equal(space.repair(samples), samples)
    assert space.contains(space.repair(samples * 1000 + 1000)).all()


@EVERY_SPACE
def test_features_are_finite_and_points_give_candidates(name: str) -> None:
    space = build(name)
    features = space.to_features(space.sample(np.random.default_rng(1), 20))
    assert len(features) == 20
    assert np.isfinite(features).all()
    points = np.random.default_rng(1).random((20, space.dimension))
    assert space.contains(space.to_candidates(points)).tolist() == [True] * 20


@EVERY_SPACE
def test_distances_are_symmetric_and_zero_to_itself(name: str) -> None:
    space = build(name)
    samples = space.sample(np.random.default_rng(1), 5)
    distances = space.pairwise_distance(samples, samples)
    assert distances.shape == (5, 5)
    assert np.allclose(distances, distances.T)
    assert np.allclose(np.diag(distances), 0)
    assert (distances >= 0).all()
