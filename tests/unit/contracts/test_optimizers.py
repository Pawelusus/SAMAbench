import json

import numpy as np
import pytest

from samabench.core.arrays import FloatMatrix
from samabench.core.optimizer import Optimizer
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import optimizers
from tests.unit.contracts.checks import (
    build,
    check_file_names,
    every_component,
    example_space,
)

EVERY_OPTIMIZER = pytest.mark.parametrize("name", every_component(optimizers))


def started(name: str, space: SearchSpace, seed: int = 1) -> Optimizer:
    """Build an optimizer and tell it an initial design it has not proposed."""
    optimizer = build(optimizers, name, space, seed)
    size = max(optimizer.batch_size, optimizer.minimum_initial_points)
    design = space.sample(np.random.default_rng(99), size)
    optimizer.tell(design, np.arange(size, dtype=np.float64))
    return optimizer


def check_proposal(proposal: FloatMatrix, count: int, space: SearchSpace) -> None:
    assert np.shape(proposal) == (count, space.dimension)
    assert space.contains(proposal).all()


def test_every_file_registers_one_optimizer_under_its_own_name() -> None:
    check_file_names(optimizers)


@EVERY_OPTIMIZER
def test_optimizer_describes_itself(name: str) -> None:
    space = example_space()
    optimizer = build(optimizers, name, space)
    assert optimizer.identity == name
    assert optimizer.space is space
    assert optimizer.batch_size >= 1
    assert optimizer.minimum_initial_points >= 1
    assert optimizer.accepts_ask_count(optimizer.batch_size)


@EVERY_OPTIMIZER
def test_every_accepted_number_of_candidates_is_proposed(name: str) -> None:
    space = example_space()
    optimizer = started(name, space)
    check_proposal(optimizer.ask(), optimizer.batch_size, space)
    for count in range(1, 3 * optimizer.batch_size + 1):
        if optimizer.accepts_ask_count(count):
            check_proposal(optimizer.ask(count), count, space)


@EVERY_OPTIMIZER
def test_optimizer_can_be_told_only_a_part_of_its_proposal(name: str) -> None:
    space = example_space()
    optimizer = started(name, space)
    optimizer.tell(optimizer.ask()[:1], np.array([-1.0]))
    check_proposal(optimizer.ask(), optimizer.batch_size, space)


@EVERY_OPTIMIZER
def test_seed_decides_the_proposals(name: str) -> None:
    space = example_space()
    proposals = [started(name, space, seed).ask() for seed in (1, 1, 2)]
    assert np.array_equal(proposals[0], proposals[1])
    assert not np.array_equal(proposals[0], proposals[2])


@EVERY_OPTIMIZER
def test_diagnostics_can_be_written_as_json(name: str) -> None:
    diagnostics = started(name, example_space()).diagnostics()
    assert json.loads(json.dumps(diagnostics, allow_nan=False)) == diagnostics
