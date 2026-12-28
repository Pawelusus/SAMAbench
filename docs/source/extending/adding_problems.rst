Adding a problem
================

A problem calculates how good a candidate is. This page adds a small one from start to end:
the sum of the absolute values of all variables. :doc:`../extending` explains what all
components have in common.


The file
--------

Create ``src/samabench/problems/absolute_sum.py``:

.. code-block:: python

   """A problem that adds up absolute values."""

   from math import fsum

   from samabench.core.arrays import FloatMatrix
   from samabench.core.component_config import ComponentConfig
   from samabench.core.constants import ObjectiveDirection
   from samabench.registry.builtins import problems


   class AbsoluteSum:
       """Minimizes the sum of absolute values; the optimum is 0 where all are 0.

       Args:
           dimension: The number of variables, at least 1.
       """

       identity = "absolute_sum"
       objective_direction = ObjectiveDirection.MINIMIZE
       space_replaceable = True

       def __init__(self, dimension: int) -> None:
           self.dimension = dimension

       @property
       def default_space(self) -> ComponentConfig:
           """Every variable between -3 and 7."""
           return ComponentConfig(
               "continuous_space",
               {"lower": [-3.0] * self.dimension, "upper": [7.0] * self.dimension},
           )

       def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
           """Add up the absolute values of each candidate.

           Args:
               X: One candidate per row.
           """
           return tuple(fsum(abs(x) for x in row) for row in X)


   @problems.register("absolute_sum", example={"dimension": 2})
   def create_absolute_sum(*, dimension: int) -> AbsoluteSum:
       """Build ``absolute_sum``.

       Args:
           dimension: The number of variables, at least 1.

       Raises:
           ValueError: If ``dimension`` is below 1.
       """
       if dimension < 1:
           raise ValueError("dimension must be at least 1")
       return AbsoluteSum(dimension)

No other file has to change. To try it, copy ``examples/sphere_ga_ps_rbf.json`` and choose
the new problem there:

.. code-block:: json

   "problem": {"name": "absolute_sum", "parameters": {"dimension": 2}}


What a run expects
------------------

- ``evaluate_batch`` returns one finite number per row, in the same order. Anything else ends
  the run with an error.
- The same candidate always gets the same value. A problem that needs random numbers uses a
  fixed seed.
- For a problem where high values are better, set ``objective_direction`` to
  ``ObjectiveDirection.MAXIMIZE`` and return the values as they are.
- ``default_space`` has as many variables as ``dimension`` says. If the best point is known,
  keep it out of the middle. An optimizer that tends towards the middle would otherwise look
  better than it is.
- The matrix is read-only. Copy it before you change it.


Problems with a simulation
--------------------------

``src/samabench/problems/cantilever_beam.py`` simulates a beam. It has the same parts, and
shows what else such a problem can need:

- **Fixed bounds.** Its variables are lengths and angles, so other bounds would make no
  sense. With ``space_replaceable = False``, a config with a ``space`` section is refused.
- **Limits.** The library has no constraints. The beam adds a penalty to the value of a
  candidate that uses too much material, which also tells the surrogate how far it is above
  the limit.
- **Values of a similar size.** The worst beams bend 1000 times as far as a solid plate.
  With the logarithm of this number as the value, they do not hide the differences between
  good beams.
- **One thread.** Several runs at once would otherwise compete for the same processor cores,
  and the last digits of a value would depend on the number of threads.

If a simulation needs another package, see "Optional packages" in :doc:`../extending`.


Testing it
----------

Some tests run for every problem, so they find the new one by themselves:

.. code-block:: bash

   uv run pytest tests/unit/contracts/test_problems.py

They check that every candidate gets a finite number, which does not depend on earlier calls
or on the order of the rows. They cannot know the right values, so add a test of your own
with candidates whose values you know.
