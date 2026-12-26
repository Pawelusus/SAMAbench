import numpy as np
import pytest

from samabench.registry.builtins import initial_designs
from tests.unit.contracts.checks import (
    build,
    check_file_names,
    every_component,
    example_space,
)

EVERY_DESIGN = pytest.mark.parametrize("name", every_component(initial_designs))


def test_every_file_registers_one_design_under_its_own_name() -> None:
    check_file_names(initial_designs)


@EVERY_DESIGN
def test_design_has_the_promised_size_and_lies_inside_the_space(name: str) -> None:
    space = example_space()
    design = build(initial_designs, name, space)
    candidates = design.generate(space)
    assert design.identity == name
    assert np.shape(candidates) == (design.size, space.dimension)
    assert space.contains(candidates).all()


@EVERY_DESIGN
def test_seed_decides_the_design(name: str) -> None:
    space = example_space()
    first, again, other = (
        build(initial_designs, name, space, seed).generate(space) for seed in (1, 1, 2)
    )
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
