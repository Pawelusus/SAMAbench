from itertools import permutations
from typing import Any

import numpy as np
import pytest

from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import optimizers
from samabench.spaces.continuous_space import ContinuousSpace

LOWER, UPPER = np.array([0.0, -50.0, 10.0]), np.array([10.0, 50.0, 20.0])
SPACE = ContinuousSpace(LOWER.tolist(), UPPER.tolist())


def differential_evolution(
    size: int, space: SearchSpace = SPACE, **parameters: Any
) -> Any:
    """Build one without giving it a population."""
    parameters["population_size"] = size
    rng = np.random.default_rng(1)
    return optimizers.create("differential_evolution", parameters, space=space, rng=rng)


def started(
    size: int, space: SearchSpace = SPACE, **parameters: Any
) -> tuple[Any, FloatMatrix]:
    """Build one, and give it a random population with the fitness 1, 2, 3 and so on."""
    optimizer = differential_evolution(size, space, **parameters)
    population = space.sample(np.random.default_rng(2), size)
    optimizer.tell(population, np.arange(1.0, size + 1))
    return optimizer, population


def population_of(optimizer: Any) -> Any:
    """Find out the population of an optimizer with a crossover rate of 0.

    Each child differs from its parent in one of the three variables. The median of many
    children is therefore the parent.
    """
    children = optimizer.ask(99 * optimizer.batch_size)
    return np.median(children.reshape(optimizer.batch_size, 99, -1), axis=1)


def possible_mutants(population: FloatMatrix, parent: int, factor: float) -> Any:
    """List all mutants that three different members besides the parent can form."""
    others = np.delete(population, parent, axis=0)
    return np.array([a + factor * (b - c) for a, b, c in permutations(others, 3)])


@pytest.mark.parametrize(
    "name,value",
    [
        ("population_size", 3),
        ("scale_factor", 0.0),
        ("scale_factor", 2.1),
        ("crossover_rate", -0.1),
        ("crossover_rate", 1.1),
    ],
)
def test_setting_outside_its_range_is_refused(name: str, value: float) -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(ComponentError, match=f"{name} must be") as caught:
        optimizers.create("differential_evolution", {name: value}, space=SPACE, rng=rng)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_mutants_combine_three_other_members_and_stay_inside() -> None:
    optimizer, population = started(4, crossover_rate=1.0, scale_factor=0.8)
    children = optimizer.ask(400).reshape(4, 100, 3)
    any_outside = False
    for parent, own_children in enumerate(children):
        mutants = possible_mutants(population, parent, 0.8)
        # A value outside the bounds moves halfway between the parent and the bound.
        halfway = (population[parent] + np.clip(mutants, LOWER, UPPER)) / 2
        outside = (mutants < LOWER) | (mutants > UPPER)
        expected = np.where(outside, halfway, mutants)
        found = np.isclose(own_children[:, None], expected[None]).all(axis=2)
        assert found.any(axis=1).all()
        # All six mutants occur, so every child draws its members on its own.
        assert found.any(axis=0).all()
        any_outside |= bool(outside.any())
    assert any_outside


@pytest.mark.parametrize("rate,share", [(0.0, 1 / 3), (0.4, 0.6), (1.0, 1.0)])
def test_child_takes_some_variables_from_its_mutant(rate: float, share: float) -> None:
    # One of three variables always comes from the mutant, the others at the given rate.
    optimizer, population = started(4, crossover_rate=rate)
    changed = optimizer.ask(4000) != np.repeat(population, 1000, axis=0)
    assert changed.any(axis=1).all()
    assert changed.mean(axis=0) == pytest.approx([share] * 3, abs=0.05)


def test_child_replaces_only_its_own_parent_and_only_if_it_is_better() -> None:
    optimizer, population = started(5, crossover_rate=0.0)
    children = optimizer.ask()
    # The parents have the fitness 1 to 5. The last child is not told at all.
    order = [3, 1, 0, 2]
    optimizer.tell(children[order], np.array([3.5, 2.0, 0.5, 9.0]))
    expected = [children[0], population[1], population[2], children[3], population[4]]
    assert np.array_equal(population_of(optimizer), expected)


def test_best_of_several_children_replaces_the_parent() -> None:
    optimizer, _ = started(4, crossover_rate=0.0)
    children = optimizer.ask(12)
    fitness = np.array([0.7, 0.5, 0.6] * 4)
    optimizer.tell(children, fitness)
    assert np.array_equal(population_of(optimizer), children[1::3])


def test_equal_children_count_for_different_parents() -> None:
    optimizer = differential_evolution(4)
    optimizer.tell(np.tile(LOWER, (4, 1)), np.array([1.0, 2.0, 3.0, 4.0]))
    optimizer.tell(optimizer.ask(), np.full(4, 1.5))
    assert optimizer.diagnostics()["mean_told_fitness"] == (1 + 3 * 1.5) / 4


def test_candidate_that_was_not_proposed_replaces_the_worst_member() -> None:
    optimizer = differential_evolution(4, crossover_rate=0.0)
    rows = SPACE.sample(np.random.default_rng(3), 7)
    optimizer.tell(rows[:5], np.array([5.0, 9.0, 6.0, 7.0, 8.0]))
    assert np.array_equal(population_of(optimizer), rows[[0, 4, 2, 3]])
    optimizer.tell(rows[5:], np.array([8.5, 5.5]))
    assert np.array_equal(population_of(optimizer), rows[[0, 6, 2, 3]])


def test_children_of_one_parent_form_a_group() -> None:
    optimizer, _ = started(4)
    for count, multiple in ((12, 3), (None, 1)):
        optimizer.ask(count)
        groups, quotas = optimizer.candidate_groups()
        assert groups.tolist() == [n for n in range(4) for _ in range(multiple)]
        assert quotas.tolist() == [1] * 4
        assert quotas.sum() == optimizer.group_quota_total


def test_only_multiples_of_the_population_can_be_asked_for() -> None:
    accepted = [n for n in range(13) if differential_evolution(4).accepts_ask_count(n)]
    assert accepted == [4, 8, 12]


def test_every_child_is_repaired() -> None:
    class WholeNumbers(ContinuousSpace):
        """Repairs a candidate by rounding it."""

        def repair(self, X: FloatMatrix) -> FloatMatrix:
            return np.round(super().repair(X))

    optimizer, _ = started(20, WholeNumbers([0.0, 0.0], [9.0, 9.0]))
    children = optimizer.ask()
    assert np.array_equal(children, np.round(children))


def test_proposal_without_a_full_population_is_refused() -> None:
    optimizer = differential_evolution(4)
    optimizer.tell(np.tile(LOWER, (2, 1)), np.zeros(2))
    with pytest.raises(RuntimeError, match="needs 4 told candidates, but has 2"):
        optimizer.ask()


def test_diagnostics_describe_the_population() -> None:
    optimizer, _ = started(4)
    optimizer.ask()
    assert optimizer.diagnostics() == {
        "generations": 1,
        "best_told_fitness": 1.0,
        "mean_told_fitness": 2.5,
    }
