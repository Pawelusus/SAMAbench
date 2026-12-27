"""A genetic algorithm whose candidates are rows of numbers."""

import math

import numpy as np

from samabench.core.arrays import FloatMatrix, FloatVector, IntVector
from samabench.core.optimizer import OptimizerBase
from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import optimizers


class GeneticAlgorithm(OptimizerBase):
    """Improves a population of candidates by crossover and mutation.

    In every generation, each member of the population is a parent once. Some parents
    form random pairs, and each pair has two children. Each of the other parents has one
    child: a copy in which some variables have new random values. The best of the old
    population and the told candidates then form the next population.

    A strategy can ask for several times as many children. Every pair and every mutated
    parent then has that many times as many, and these children form a group. The
    strategy can select as many from each group as there would normally be.

    A mutated child can be an unchanged copy of its parent. It is evaluated all the same,
    so it uses up one evaluation of the budget.

    A told fitness counts the same whether it was measured or predicted. A candidate
    whose prediction is far too good can therefore stay in the population, and become a
    parent, without ever being evaluated.

    Args:
        space: The search space of the candidates.
        rng: The source of random numbers.
        population_size: The number of candidates in the population, at least 2, and in
            each generation of the usual size.
        crossover_fraction: The share of the parents that form pairs, from 0 to 1.
        blend_gamma: How far children of a pair may lie outside the range between their
            parents, as a share of that range, at least 0.
        gene_mutation_rate: How likely each variable of a mutated child is to get a new
            value, from 0 to 1.
    """

    identity = "genetic_algorithm"

    def __init__(
        self,
        space: SearchSpace,
        rng: np.random.Generator,
        population_size: int,
        crossover_fraction: float,
        blend_gamma: float,
        gene_mutation_rate: float,
    ) -> None:
        self.space = space
        self.batch_size = self.minimum_initial_points = population_size
        self.group_quota_total = population_size
        self._rng = rng
        self._paired = _paired_parents(population_size, crossover_fraction)
        self._blend_gamma = blend_gamma
        self._gene_mutation_rate = gene_mutation_rate
        self._population: FloatMatrix = np.empty((0, space.dimension))
        self._fitness: FloatVector = np.empty(0)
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
            One child per row: first those of the pairs, then the mutated ones.

        Raises:
            RuntimeError: If it has been told fewer candidates than the population needs.
        """
        if len(self._population) < self.batch_size:
            raise RuntimeError(
                f"the population needs {self.batch_size} told candidates, but has "
                f"{len(self._population)}"
            )
        self._multiple = 1 if count is None else count // self.batch_size
        self._generations += 1
        parents = self._population[self._rng.permutation(self.batch_size)]
        paired, others = parents[: self._paired], parents[self._paired :]
        first, second, mutated = (
            np.repeat(rows, self._multiple, axis=0)
            for rows in (paired[::2], paired[1::2], others)
        )
        children = [self._cross(first, second), self._mutate(mutated)]
        return self.space.repair(np.vstack(children))

    def candidate_groups(self) -> tuple[IntVector, IntVector]:
        """Tell which of the children proposed last have the same parents.

        In a generation of the usual size, every child is its own group, because there
        is nothing to select.

        Returns:
            The group number of each child, and how many children to select from each
            group: two for a pair of parents, and one for a mutated parent.
        """
        pairs, others = self._paired // 2, self.batch_size - self._paired
        quotas = np.repeat(np.array([2, 1], dtype=np.int64), [pairs, others])
        if self._multiple == 1:
            quotas = np.ones(self.batch_size, dtype=np.int64)
        numbers = np.arange(len(quotas), dtype=np.int64)
        return np.repeat(numbers, quotas * self._multiple), quotas

    def tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
        """Keep the best of the population and the told candidates.

        Of equally good ones, the older are kept.

        Args:
            candidates: One candidate per row, all inside the search space.
            fitness: One finite number per candidate; lower is better.
        """
        rows = np.vstack([self._population, candidates])
        values = np.concatenate([self._fitness, fitness])
        best = np.argsort(values, kind="stable")[: self.batch_size]
        self._population, self._fitness = rows[best], values[best]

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

    def _cross(self, first: FloatMatrix, second: FloatMatrix) -> FloatMatrix:
        """Make two children for each pair of parents.

        Every variable of a child is a random mix of the values of its parents. The
        second child gets the opposite mix.

        Args:
            first: One parent of each pair.
            second: The other one, in the same order.

        Returns:
            Two rows per pair, one after the other. They may lie outside the space.
        """
        share = self._rng.uniform(
            -self._blend_gamma, 1 + self._blend_gamma, first.shape
        )
        children = np.stack(
            [
                share * first + (1 - share) * second,
                share * second + (1 - share) * first,
            ],
            axis=1,
        )
        return children.reshape(-1, self.space.dimension)

    def _mutate(self, parents: FloatMatrix) -> FloatMatrix:
        """Copy parents and give some of their variables a new random value.

        Args:
            parents: One parent per row.

        Returns:
            One child per parent, in the same order.
        """
        redrawn = self._rng.random(parents.shape) < self._gene_mutation_rate
        return np.where(redrawn, self.space.sample(self._rng, len(parents)), parents)


@optimizers.register("genetic_algorithm", example={"population_size": 4})
def create_genetic_algorithm(
    *,
    space: SearchSpace,
    rng: np.random.Generator,
    population_size: int = 40,
    crossover_fraction: float = 0.7,
    blend_gamma: float = 0.4,
    gene_mutation_rate: float = 0.3,
) -> GeneticAlgorithm:
    """Build ``genetic_algorithm``.

    Args:
        space: The search space of the candidates.
        rng: The source of random numbers.
        population_size: The number of candidates in the population and in each
            generation, at least 2.
        crossover_fraction: The share of the parents that form pairs, from 0 to 1.
        blend_gamma: How far children of a pair may lie outside the range between their
            parents, as a share of that range, at least 0.
        gene_mutation_rate: How likely each variable of a mutated child is to get a new
            value, from 0 to 1.

    Raises:
        ValueError: If a value is outside its range.
    """
    if population_size < 2:
        raise ValueError("population_size must be at least 2")
    if not 0 <= crossover_fraction <= 1:
        raise ValueError("crossover_fraction must be from 0 to 1")
    if blend_gamma < 0:
        raise ValueError("blend_gamma must be at least 0")
    if not 0 <= gene_mutation_rate <= 1:
        raise ValueError("gene_mutation_rate must be from 0 to 1")
    return GeneticAlgorithm(
        space,
        rng,
        population_size,
        crossover_fraction,
        blend_gamma,
        gene_mutation_rate,
    )


def _paired_parents(population_size: int, crossover_fraction: float) -> int:
    """Calculate how many parents form pairs.

    Args:
        population_size: The number of parents.
        crossover_fraction: The share of them that should form pairs.

    Returns:
        The even number closest to that share. If two are equally close, it is the
        higher one, unless there are not enough parents for it.
    """
    # Unlike this, Python's round() would turn 2.5 pairs into 2.
    paired = 2 * math.floor(crossover_fraction * population_size / 2 + 0.5)
    return paired if paired <= population_size else population_size - 1
