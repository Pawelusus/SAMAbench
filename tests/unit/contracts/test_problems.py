import pytest

from samabench.registry.builtins import problems
from tests.unit.contracts.checks import check_file_names, check_problem, every_component


def test_every_file_registers_one_problem_under_its_own_name() -> None:
    check_file_names(problems)


@pytest.mark.parametrize("name", every_component(problems))
def test_problem_gives_every_candidate_a_value_of_its_own(name: str) -> None:
    check_problem(name)
