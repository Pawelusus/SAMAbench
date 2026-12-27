Adding an optimizer
===================

This page builds a small optimizer from start to end. It proposes candidates around the
best one it knows. :doc:`../extending` explains what all components have in common.


The file
--------

Create ``src/samabench/optimizers/local_search.py``:

.. code-block:: python

   """An optimizer that searches around the best candidate."""

   import numpy as np

   from samabench.core.arrays import FloatMatrix, FloatVector
   from samabench.core.optimizer import OptimizerBase
   from samabench.core.search_space import SearchSpace
   from samabench.registry.builtins import optimizers


   class LocalSearch(OptimizerBase):
       """Proposes candidates around the best one it has been told.

       Args:
           space: The search space of the candidates.
           rng: The source of random numbers.
           batch_size: The number of candidates in each generation, at least 1.
           reach: How far to go from the best candidate towards a random one, from 0 to 1.
       """

       identity = "local_search"
       minimum_initial_points = 1

       def __init__(
           self,
           space: SearchSpace,
           rng: np.random.Generator,
           batch_size: int,
           reach: float,
       ) -> None:
           self.space = space
           self.batch_size = batch_size
           self._rng = rng
           self._reach = reach
           self._best: FloatVector = np.empty(0)
           self._best_fitness = float("inf")

       def ask(self, count: int | None = None) -> FloatMatrix:
           """Propose the next generation of candidates.

           Args:
               count: Always ``None``, because only ``batch_size`` is possible.
           """
           targets = self.space.sample(self._rng, self.batch_size)
           return self.space.repair(self._best + self._reach * (targets - self._best))

       def tell(self, candidates: FloatMatrix, fitness: FloatVector) -> None:
           """Remember the best candidate.

           Args:
               candidates: One candidate per row.
               fitness: One number per candidate; lower is better.
           """
           position = int(np.argmin(fitness))
           if fitness[position] < self._best_fitness:
               self._best = candidates[position]
               self._best_fitness = float(fitness[position])

       def diagnostics(self) -> dict[str, object]:
           """Describe the state for the output files."""
           return {"best_told_fitness": self._best_fitness}


   @optimizers.register("local_search", example={"batch_size": 4})
   def create_local_search(
       *,
       space: SearchSpace,
       rng: np.random.Generator,
       batch_size: int = 10,
       reach: float = 0.2,
   ) -> LocalSearch:
       """Build ``local_search``.

       Args:
           space: The search space of the candidates.
           rng: The source of random numbers.
           batch_size: The number of candidates in each generation, at least 1.
           reach: How far to go from the best candidate towards a random one, from 0 to 1.

       Raises:
           ValueError: If a value is outside its range.
       """
       if batch_size < 1:
           raise ValueError("batch_size must be at least 1")
       if not 0 <= reach <= 1:
           raise ValueError("reach must be from 0 to 1")
       return LocalSearch(space, rng, batch_size, reach)

No other file has to change. A config can now choose it:

.. code-block:: json

   {"name": "local_search", "parameters": {"batch_size": 10, "reach": 0.1}}


What a run does
---------------

A run first evaluates the initial design. It tells the optimizer the best ``batch_size``
candidates of it, best first, or all of them if there are fewer. After that, it calls
``ask`` and ``tell`` in turns. ``diagnostics`` is called after every ``tell``, and its
result ends up in the snapshots and in ``final.json``.


What a run expects
------------------

- ``ask`` returns one candidate per row, all inside the search space. ``space.repair`` moves
  a candidate inside, and ``space.sample`` draws random ones. With these two, the optimizer
  does not have to know the bounds.
- ``tell`` accepts any candidates. Some that were proposed can be missing, and some that
  were never proposed can be among them.
- A told value can be a prediction of a surrogate instead of a measurement. The optimizer
  cannot tell the difference.
- Lower values are better, also for a problem that is maximized.
- The arrays are read-only. Copy one before you change it.
- All random numbers come from ``rng`` or ``seed``, which the library supplies. Otherwise a
  run cannot be repeated.
- ``diagnostics`` returns only values that JSON can hold, so no NumPy arrays, NaN or
  infinity.
- ``minimum_initial_points`` is the smallest initial design the optimizer can start with. A
  config with a smaller one is refused.

A run checks the candidates. If something is wrong, it ends with an error that names the
optimizer.


Optional parts
--------------

``OptimizerBase`` has a simple answer for these. Override them only if they do not fit:

``accepts_ask_count``
   Some strategies want more candidates than ``batch_size``, so that a surrogate can choose
   among them. If the optimizer can propose other numbers, return ``True`` for them, and
   use the ``count`` that ``ask`` then gets.
``group_quota_total``, ``candidate_groups``
   Candidates can belong together, for example because they have the same parents. A
   strategy can then select the best of each group instead of the best of all.
   ``candidate_groups`` returns the group number of each candidate proposed last, and how
   many to select from each group. ``group_quota_total`` is the sum of these numbers to
   select.

``src/samabench/optimizers/genetic_algorithm.py`` overrides all three.


Testing it
----------

Some tests run for every optimizer, so they find the new one by themselves:

.. code-block:: bash

   uv run pytest tests/unit/contracts/test_optimizers.py

They check the proposals, the seed and the diagnostics. They cannot know whether the
optimizer finds good candidates, so add a test of your own for the way it searches.
