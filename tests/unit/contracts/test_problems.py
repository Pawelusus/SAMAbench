import numpy as np
import pytest

from samabench.archive.measured import is_finite_number
from samabench.core.problem import Problem
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import problems, spaces
from tests.unit.contracts.checks import check_file_names, every_component

EVERY_PROBLEM = pytest.mark.parametrize("name", every_component(problems))


def build(name: str) -> tuple[Problem, SearchSpace]:
    """Build a problem from its example, and its default space."""
    problem = problems.create(name, problems.registration(name).example)
    default = problem.default_space
    return problem, spaces.create(default.name, default.parameters)


def test_every_file_registers_one_problem_under_its_own_name() -> None:
    check_file_names(problems)


@EVERY_PROBLEM
def test_problem_fits_its_default_space(name: str) -> None:
    problem, space = build(name)
    assert problem.identity == name
    assert problem.dimension == space.dimension


@EVERY_PROBLEM
def test_every_candidate_gets_a_finite_value(name: str) -> None:
    problem, space = build(name)
    rows = space.sample(np.random.default_rng(1), 5)
    values = list(problem.evaluate_batch(rows))
    assert len(values) == 5
    assert all(map(is_finite_number, values))


@EVERY_PROBLEM
def test_values_do_not_depend_on_earlier_calls_or_the_order(name: str) -> None:
    problem, space = build(name)
    rows = space.sample(np.random.default_rng(1), 5)
    values = list(problem.evaluate_batch(rows))
    assert list(problem.evaluate_batch(rows)) == values
    assert list(problem.evaluate_batch(rows[::-1])) == values[::-1]
    assert [list(problem.evaluate_batch(row[None, :]))[0] for row in rows] == values
