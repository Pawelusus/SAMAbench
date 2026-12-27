"""Differential evolution, whose children compete with their own parents."""

from collections import defaultdict

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector, IntVector
from samabench.core.optimizer import OptimizerBase
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import optimizers


class DifferentialEvolution(OptimizerBase):
    """Improves every member of a population with differences between other members.

    In every generation, each member of the population is the parent of one child. Three
    other random members form a mutant: the first one plus a multiple of the difference
    between the second and the third. The child takes some variables from the mutant and
    the others from its parent. It replaces its parent if it is better. This variant is
    known as ``rand/1/bin``.

    The steps get smaller by themselves while the members of the population move closer
    together.

    A strategy can ask for several times as many children. Every parent then has that
    many, each with a mutant of its own, and these children form a group.

    A parent whose children are not told stays in the population. A candidate that is
    told without being proposed, such as those of the initial design, takes a free place
    in the population, or that of the worst member if it is better.

    A told fitness counts the same whether it was measured or predicted. A candidate
    whose prediction is far too good can therefore stay in the population, and become a
    parent, without ever being evaluated.

    Args:
        space: The search space of the candidates.
        rng: The source of random numbers.
        population_size: The number of candidates in the population, at least 4, and in
            each generation of the usual size.
        scale_factor: What the difference between two members is multiplied by, above 0.
        crossover_rate: How likely each variable of a child is to come from the mutant,
            from 0 to 1. One random variable always does.
    """

    identity = "differential_evolution"

    def __init__(
        self,
        space: SearchSpace,
        rng: np.random.Generator,
        population_size: int,
        scale_factor: float,
        crossover_rate: float,
    ) -> None:
        self.space = space
        self.batch_size = self.minimum_initial_points = population_size
        self.group_quota_total = population_size
        self._rng = rng
        self._scale_factor = scale_factor
        self._crossover_rate = crossover_rate
        self._population: FloatMatrix = np.zeros((population_size, space.dimension))
        # A free place is worse than every candidate.
        self._fitness: FloatVector = np.full(population_size, np.inf)
        # The positions of the parents of each child that was proposed but not told.
        self._parents: dict[bytes, list[int]] = {}
        self._generations = 0
        self._multiple = 1

    def accepts_ask_count(self, count: int) -> bool:
        """Accept every multiple of ``batch_size``.

        Args:
            count: The number of candidates, at least 1.
        """
        return count >= 1 and count % self.batch_size == 0

    def ask(self, count: int | None = None) -> FloatMatrix:
        """Propose the children of the current population.

        Args:
            count: The number of children, a multiple of ``batch_size``, or ``None``
                for ``batch_size`` itself.

        Returns:
            One child per row. Those of the same parent follow each other.

        Raises:
            RuntimeError: If it has been told fewer candidates than the population needs.
        """
        members = int(np.isfinite(self._fitness).sum())
        if members < self.batch_size:
            raise RuntimeError(
                f"the population needs {self.batch_size} told candidates, but has "
                f"{members}"
            )
        self._multiple = 1 if count is None else count // self.batch_size
        self._generations += 1
        positions = np.repeat(np.arange(self.batch_size), self._multiple)
        parents = self._population[positions]
        children = self._move_inside(
            self._cross(parents, self._mutants(positions)), parents
        )
        self._parents = defaultdict(list)
        for position, child in zip(positions.tolist(), children, strict=True):
            self._parents[child.tobytes()].append(position)
        return children

    def candidate_groups(self) -> tuple[IntVector, IntVector]:
        """Tell which of the children proposed last have the same parent.

        Returns:
            The group number of each child, and how many children to select from each
            group, which is always one.
        """
        numbers = np.arange(self.batch_size, dtype=np.int64)
        return np.repeat(numbers, self._multiple), np.ones_like(numbers)

    def tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
        """Replace each parent by its child if the child is better.

        A child that is only as good as its parent does not replace it.

        Args:
            candidates: One candidate per row, all inside the search space.
            fitness: One finite number per candidate; lower is better.
        """
        for candidate, value in zip(candidates, fitness, strict=True):
            parents = self._parents.get(candidate.tobytes())
            # Equal children can have different parents. Each counts for one of them.
            rival = parents.pop(0) if parents else int(np.argmax(self._fitness))
            if value < self._fitness[rival]:
                self._population[rival] = candidate
                self._fitness[rival] = value

    def diagnostics(self) -> dict[str, object]:
        """Describe the population for the output files.

        Returns:
            The number of generations proposed so far, and the best and the mean fitness
            in the population as they were told, so predictions can be among them.
        """
        return {
            "generations": self._generations,
            "best_told_fitness": float(np.min(self._fitness)),
            "mean_told_fitness": float(np.mean(self._fitness)),
        }

    def _mutants(self, positions: IntVector) -> FloatMatrix:
        """Combine three random members of the population for each child.

        Args:
            positions: The position of each child's parent in the population.

        Returns:
            One row per child. It may lie outside the space.
        """
        # The three lowest of the random keys choose the members, never the parent.
        keys = self._rng.random((len(positions), self.batch_size))
        keys[np.arange(len(positions)), positions] = np.inf
        chosen = np.argsort(keys, axis=1)[:, :3]
        plus, minus = self._population[chosen[:, 1]], self._population[chosen[:, 2]]
        return self._population[chosen[:, 0]] + self._scale_factor * (plus - minus)

    def _cross(self, parents: FloatMatrix, mutants: FloatMatrix) -> FloatMatrix:
        """Take every variable of a child from its parent or from its mutant.

        Args:
            parents: The parent of each child.
            mutants: The mutant of each child, in the same order.

        Returns:
            One child per row, with at least one variable of its mutant.
        """
        count, dimension = parents.shape
        from_mutant = self._rng.random(parents.shape) < self._crossover_rate
        always = self._rng.integers(dimension, size=count)
        from_mutant[np.arange(count), always] = True
        return np.where(from_mutant, mutants, parents)

    def _move_inside(self, children: FloatMatrix, parents: FloatMatrix) -> FloatMatrix:
        """Move values outside the space halfway between the parent and the bound.

        On the bound itself, many children would have the same value.

        Args:
            children: One child per row.
            parents: The parent of each child, inside the space.

        Returns:
            One child per row, all inside the space.
        """
        repaired = self.space.repair(children)
        halfway = (parents + repaired) / 2
        return self.space.repair(np.where(repaired == children, children, halfway))


@optimizers.register("differential_evolution", example={"population_size": 4})
def create_differential_evolution(
    *,
    space: SearchSpace,
    rng: np.random.Generator,
    population_size: int = 40,
    scale_factor: float = 0.5,
    crossover_rate: float = 0.9,
) -> DifferentialEvolution:
    """Build ``differential_evolution``.

    Args:
        space: The search space of the candidates.
        rng: The source of random numbers.
        population_size: The number of candidates in the population and in each
            generation, at least 4: a parent and the three members of its mutant.
        scale_factor: What the difference between two members is multiplied by, above 0
            and at most 2.
        crossover_rate: How likely each variable of a child is to come from the mutant,
            from 0 to 1. One random variable always does.

    Raises:
        ValueError: If a value is outside its range.
    """
    if population_size < 4:
        raise ValueError("population_size must be at least 4")
    if not 0 < scale_factor <= 2:
        raise ValueError("scale_factor must be above 0 and at most 2")
    if not 0 <= crossover_rate <= 1:
        raise ValueError("crossover_rate must be from 0 to 1")
    return DifferentialEvolution(
        space, rng, population_size, scale_factor, crossover_rate
    )
