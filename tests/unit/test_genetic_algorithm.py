from typing import Any

import numpy as np
import pytest

from samabench.core.arrays import FloatMatrix
from samabench.core.search_space import SearchSpace
from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import optimizers
from samabench.spaces.continuous_space import ContinuousSpace

SPACE = ContinuousSpace([-5.0, 0.0], [5.0, 100.0])
# Every child is a copy of its parent, so a proposal shows the whole population.
ONLY_COPIES: dict[str, Any] = {"crossover_fraction": 0.0, "gene_mutation_rate": 0.0}


def genetic_algorithm(size: int, space: SearchSpace = SPACE, **parameters: Any) -> Any:
    """Build one without giving it a population."""
    parameters["population_size"] = size
    rng = np.random.default_rng(1)
    return optimizers.create("genetic_algorithm", parameters, space=space, rng=rng)


def started(
    size: int, space: SearchSpace = SPACE, **parameters: Any
) -> tuple[Any, FloatMatrix]:
    """Build one, and give it a random population."""
    optimizer = genetic_algorithm(size, space, **parameters)
    population = space.sample(np.random.default_rng(2), size)
    optimizer.tell(population, np.zeros(size))
    return optimizer, population


def is_in(rows: FloatMatrix, others: FloatMatrix) -> Any:
    """Tell for each row whether it is one of the others."""
    return (rows[:, None, :] == others[None, :, :]).all(axis=2).any(axis=1)


def first_variables(optimizer: Any) -> list[float]:
    """List the population of an optimizer that proposes only copies."""
    return sorted(optimizer.ask()[:, 0].tolist())


@pytest.mark.parametrize(
    "name,value",
    [
        ("population_size", 1),
        ("crossover_fraction", -0.1),
        ("crossover_fraction", 1.1),
        ("blend_gamma", -0.1),
        ("gene_mutation_rate", -0.1),
        ("gene_mutation_rate", 1.1),
    ],
)
def test_setting_outside_its_range_is_refused(name: str, value: float) -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(ComponentError, match=f"{name} must be") as caught:
        optimizers.create("genetic_algorithm", {name: value}, space=SPACE, rng=rng)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


@pytest.mark.parametrize(
    "size,fraction,paired",
    [
        (40, 0.7, 28),
        (10, 0.5, 6),  # 2.5 pairs become 3
        (5, 0.0, 0),
        (4, 1.0, 4),
        (5, 1.0, 4),  # 2.5 pairs would need 6 parents
    ],
)
def test_share_of_the_parents_forms_pairs(
    size: int, fraction: float, paired: int
) -> None:
    optimizer, population = started(
        size, crossover_fraction=fraction, gene_mutation_rate=0.0
    )
    children = optimizer.ask()
    copies = is_in(children, population)
    assert copies.tolist() == [False] * paired + [True] * (size - paired)
    # No parent is used twice.
    assert len(np.unique(children[copies], axis=0)) == size - paired


def test_parents_are_shuffled_in_every_generation() -> None:
    optimizer, population = started(10, crossover_fraction=0.5, gene_mutation_rate=0.0)
    # Which parents were copied shows how the others were chosen as pairs.
    copied = {tuple(is_in(population, optimizer.ask()).tolist()) for _ in range(5)}
    assert len(copied) > 1


def test_children_of_a_pair_are_opposite_mixes_of_their_parents() -> None:
    optimizer, parents = started(2, crossover_fraction=1.0, blend_gamma=0.0)
    shares = []
    for _ in range(50):
        children = optimizer.ask()
        assert np.allclose(children.sum(axis=0), parents.sum(axis=0))
        shares.append((children[0] - parents[1]) / (parents[0] - parents[1]))
    assert 0 <= np.min(shares) < 0.1 and 0.9 < np.max(shares) <= 1
    # Every variable is mixed on its own.
    assert not np.isclose(*np.transpose(shares)).any()


def test_children_can_lie_a_little_outside_the_range_of_their_parents() -> None:
    optimizer = genetic_algorithm(2, crossover_fraction=1.0, blend_gamma=0.4)
    optimizer.tell(np.array([[0.0, 50.0], [1.0, 51.0]]), np.zeros(2))
    values = np.concatenate([optimizer.ask()[:, 0] for _ in range(100)])
    assert -0.4 <= values.min() < -0.3 and 1.3 < values.max() <= 1.4


def test_mutation_gives_a_share_of_the_variables_a_new_value() -> None:
    optimizer = genetic_algorithm(1000, crossover_fraction=0.0, gene_mutation_rate=0.3)
    parent = np.array([0.0, 50.0])
    optimizer.tell(np.tile(parent, (1000, 1)), np.zeros(1000))
    children = optimizer.ask()
    new = children != parent
    assert new.mean(axis=0) == pytest.approx([0.3, 0.3], abs=0.05)
    # Every variable is chosen on its own, so both are new in 0.3 * 0.3 of the children.
    assert new.all(axis=1).mean() == pytest.approx(0.09, abs=0.03)
    # The new values come from the whole range, and not only from near the old one.
    assert children[:, 1].min() < 5
    assert children[:, 1].max() > 95


def test_several_times_as_many_children_form_groups_with_the_same_parents() -> None:
    optimizer, population = started(
        6, crossover_fraction=0.6, blend_gamma=0.0, gene_mutation_rate=0.0
    )
    children = optimizer.ask(18)
    groups, quotas = optimizer.candidate_groups()
    assert groups.tolist() == [0] * 6 + [1] * 6 + [2] * 3 + [3] * 3
    assert quotas.tolist() == [2, 2, 1, 1]
    assert quotas.sum() == optimizer.group_quota_total
    copied = [np.unique(children[groups == group], axis=0) for group in (2, 3)]
    assert [len(rows) for rows in copied] == [1, 1]
    # Two children with opposite mixes add up to their parents.
    parents = children[0:12:2] + children[1:12:2]
    first, second = parents[:3], parents[3:]
    assert np.allclose(first, first[0]) and np.allclose(second, second[0])
    # Every member of the population is a parent in one group only.
    used = first[0] + second[0] + copied[0][0] + copied[1][0]
    assert np.allclose(used, population.sum(axis=0))


def test_children_of_a_usual_generation_are_groups_of_their_own() -> None:
    optimizer, _ = started(6, crossover_fraction=0.6)
    for count in (18, None):
        optimizer.ask(count)
    groups, quotas = optimizer.candidate_groups()
    assert groups.tolist() == [0, 1, 2, 3, 4, 5]
    assert quotas.tolist() == [1] * 6


def test_only_multiples_of_the_population_can_be_asked_for() -> None:
    accepted = [n for n in range(13) if genetic_algorithm(4).accepts_ask_count(n)]
    assert accepted == [4, 8, 12]


def test_every_child_is_repaired() -> None:
    class WholeNumbers(ContinuousSpace):
        """Repairs a candidate by rounding it."""

        def repair(self, X: FloatMatrix) -> FloatMatrix:
            return np.round(super().repair(X))

    optimizer, _ = started(
        20, WholeNumbers([0.0, 0.0], [9.0, 9.0]), crossover_fraction=0.5
    )
    children = optimizer.ask()
    assert np.array_equal(children, np.round(children))


def test_best_told_candidates_form_the_population() -> None:
    optimizer = genetic_algorithm(3, **ONLY_COPIES)
    optimizer.tell(
        np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]),
        np.array([5.0, 9.0, 6.0, 7.0]),
    )
    assert first_variables(optimizer) == [0, 2, 3]
    optimizer.tell(np.array([[4.0, 0.0], [5.0, 0.0]]), np.array([5.5, 8.0]))
    assert first_variables(optimizer) == [0, 2, 4]


def test_older_of_equally_good_candidates_are_kept() -> None:
    optimizer = genetic_algorithm(2, **ONLY_COPIES)
    optimizer.tell(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]), np.ones(3))
    optimizer.tell(np.array([[3.0, 0.0]]), np.ones(1))
    assert first_variables(optimizer) == [0, 1]


def test_candidate_with_a_far_too_good_prediction_stays_in_the_population() -> None:
    optimizer = genetic_algorithm(2, **ONLY_COPIES)
    optimizer.tell(np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([8.0, 9.0]))
    predicted, measured = [-100.0], [2.0]
    optimizer.tell(np.array([[2.0, 0.0]]), np.array(predicted))
    for _ in range(5):
        optimizer.tell(np.array([[3.0, 0.0]]), np.array(measured))
        assert first_variables(optimizer) == [2, 3]


def test_proposal_without_a_full_population_is_refused() -> None:
    optimizer = genetic_algorithm(3)
    optimizer.tell(np.zeros((2, 2)), np.zeros(2))
    with pytest.raises(RuntimeError, match="needs 3 told candidates, but has 2"):
        optimizer.ask()


def test_diagnostics_describe_the_population() -> None:
    optimizer = genetic_algorithm(2)
    optimizer.tell(np.zeros((3, 2)), np.array([4.0, 1.0, 2.0]))
    optimizer.ask()
    assert optimizer.diagnostics() == {
        "generations": 1,
        "best_told_fitness": 1.0,
        "mean_told_fitness": 1.5,
    }
