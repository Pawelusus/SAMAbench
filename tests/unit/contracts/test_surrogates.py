import pytest

from samabench.registry.builtins import surrogates
from tests.unit.contracts.checks import (
    check_file_names,
    check_surrogate,
    every_component,
)


def test_every_file_registers_one_surrogate_under_its_own_name() -> None:
    check_file_names(surrogates)


@pytest.mark.parametrize("name", every_component(surrogates))
def test_surrogate_learns_and_predicts(name: str) -> None:
    check_surrogate(name)
