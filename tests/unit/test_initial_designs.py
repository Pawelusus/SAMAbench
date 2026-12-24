from collections.abc import Callable

import numpy as np
import pytest

from samabench.core.initial_design import InitialDesign
from samabench.errors import ComponentError, IssueCode
from samabench.initial_designs.latin_hypercube import create_latin_hypercube
from samabench.initial_designs.sobol import create_sobol
from samabench.initial_designs.uniform import create_uniform
from samabench.spaces.continuous_space import ContinuousSpace

SPACE = ContinuousSpace([0.0, -1.0, 5.0], [10.0, 1.0, 6.0])

Create = Callable[[int, int], InitialDesign]
DESIGNS: dict[str, Create] = {
    "uniform": lambda size, seed: create_uniform(
        size=size, rng=np.random.default_rng(seed)
    ),
    "latin_hypercube": lambda size, seed: create_latin_hypercube(size=size, seed=seed),
    "sobol": lambda size, seed: create_sobol(size=size, seed=seed),
}
every_design = pytest.mark.parametrize("name", DESIGNS)


@every_design
def test_design_has_its_size_and_lies_inside(name: str) -> None:
    design = DESIGNS[name](16, 7)
    points = design.generate(SPACE)
    assert (design.identity, design.size) == (name, 16)
    assert points.shape == (16, 3)
    assert SPACE.contains(points).all()


@every_design
def test_seed_decides_the_design(name: str) -> None:
    first, again, other = (
        DESIGNS[name](16, seed).generate(SPACE) for seed in (7, 7, 8)
    )
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@every_design
@pytest.mark.parametrize("size", [0, -4])
def test_design_without_points_is_refused(name: str, size: int) -> None:
    with pytest.raises(ComponentError) as caught:
        DESIGNS[name](size, 7)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


@pytest.mark.parametrize("size", [3, 12, 100])
def test_sobol_size_must_be_a_power_of_two(size: int) -> None:
    with pytest.raises(ComponentError, match="power of two") as caught:
        create_sobol(size=size, seed=7)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_latin_hypercube_uses_every_part_of_each_range_once() -> None:
    points = SPACE.to_features(create_latin_hypercube(size=10, seed=7).generate(SPACE))
    for column in points.T:
        assert sorted((column * 10).astype(int)) == list(range(10))
