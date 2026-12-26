import numpy as np
import pytest

from samabench.archive.measured import MeasuredArchive
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import archive_managements
from tests.unit.contracts.checks import (
    build,
    check_file_names,
    every_component,
    example_space,
)

EVERY_RULE = pytest.mark.parametrize("name", every_component(archive_managements))


def test_every_file_registers_one_rule_under_its_own_name() -> None:
    check_file_names(archive_managements)


@EVERY_RULE
@pytest.mark.parametrize("direction", ObjectiveDirection)
@pytest.mark.parametrize("measured", [1, 40])
def test_rule_selects_as_many_different_measurements_as_it_promises(
    name: str, direction: ObjectiveDirection, measured: int
) -> None:
    space = example_space()
    rng = np.random.default_rng(1)
    archive = MeasuredArchive(direction)
    for position, row in enumerate(space.sample(rng, measured)):
        archive.append(1, position, row, float(rng.normal()))
    view = archive.view()
    rule = build(archive_managements, name, space)
    data = rule.select(view, space=space, reference=space.sample(rng, 5))
    assert len(data.X) == min(rule.maximum_rows(50), measured) >= 1
    rows = data.evaluation_ids - 1
    assert np.array_equal(data.X, view.X[rows])
    assert np.array_equal(data.fitness, view.fitness[rows])
