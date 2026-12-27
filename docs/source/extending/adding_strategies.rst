Adding a strategy
=================

A strategy decides which proposed candidates are evaluated. This page builds a small one
from start to end. It evaluates the candidates with the best predictions and some random
others. :doc:`../extending` explains what all components have in common.


The file
--------

Create ``src/samabench/strategies/best_and_random.py``:

.. code-block:: python

   """A strategy that evaluates the best candidates and some random others."""

   import numpy as np

   from samabench.core.constants import TellRule
   from samabench.core.strategy import (
       GenerationView,
       OptimizerDeclarations,
       RunState,
       Selection,
   )
   from samabench.errors import ConfigurationError, IssueCode
   from samabench.registry.builtins import strategies


   class BestAndRandom:
       """Evaluates the candidates with the best predictions, and some random others.

       Args:
           rng: The source of random numbers.
           best: How many of the best candidates to evaluate, at least 1.
           others: How many of the other candidates to evaluate, at least 0.
       """

       identity = "best_and_random"
       uses_surrogate = True
       accepts_scores = True
       max_prediction_generations = 0

       def __init__(self, rng: np.random.Generator, best: int, others: int) -> None:
           self._rng = rng
           self._best = best
           self._others = others

       def ask_count(self, batch_size: int) -> tuple[int | None, bool]:
           """Leave the number of candidates to the optimizer.

           Args:
               batch_size: Candidates the optimizer proposes when it is given no count.
           """
           return None, False

       def check(self, declarations: OptimizerDeclarations) -> None:
           """Refuse an optimizer that proposes fewer candidates than are evaluated.

           Args:
               declarations: What is known about the optimizer.

           Raises:
               ConfigurationError: If it does.
           """
           if self._best + self._others > declarations.rows_per_ask:
               raise ConfigurationError(
                   IssueCode.INCOMPATIBLE_COMPONENTS,
                   "the strategy evaluates more candidates than the optimizer proposes",
               )

       def required_evaluations(self, state: RunState) -> int:
           """Ask for the same number of evaluations in every iteration.

           Args:
               state: The state of the run before the next iteration.
           """
           return self._best + self._others

       def select(self, view: GenerationView) -> Selection:
           """Select the best rows, and draw from the others.

           Args:
               view: The generation to choose from.
           """
           assert view.predictions is not None  # there are some if uses_surrogate is True
           order = np.argsort(view.predictions, kind="stable")
           best, others = order[: self._best], order[self._best :]
           drawn = self._rng.choice(others, self._others, replace=False)
           return Selection(np.concatenate([best, drawn]), TellRule.EVALUATED_ONLY)


   @strategies.register("best_and_random", example={"best": 2, "others": 1})
   def create_best_and_random(
       *, rng: np.random.Generator, best: int, others: int
   ) -> BestAndRandom:
       """Build ``best_and_random``.

       Args:
           rng: The source of random numbers.
           best: How many of the best candidates to evaluate, at least 1.
           others: How many of the other candidates to evaluate, at least 0.

       Raises:
           ValueError: If a number is too small.
       """
       if best < 1 or others < 0:
           raise ValueError("best must be at least 1 and others at least 0")
       return BestAndRandom(rng, best, others)

No other file has to change. A config can now choose it:

.. code-block:: json

   {"name": "best_and_random", "parameters": {"best": 4, "others": 1}}


What a run does
---------------

Before the first evaluation, the run calls ``ask_count`` and ``check`` once. After the
initial design, every iteration goes like this:

#. ``required_evaluations`` says how many evaluations the iteration needs. If the budget has
   fewer left, the run ends.
#. The optimizer proposes a generation of candidates, and the surrogate predicts them.
#. ``select`` chooses the candidates to evaluate and says what the optimizer is told.

``select`` gets a ``GenerationView``. Apart from the candidates and their predictions, it
holds all measurements made so far, the remaining budget, and the groups of the candidates
if the optimizer has any. It returns a ``Selection`` with the positions of the chosen rows
and a rule for the optimizer:

=========== ================== ==========================================================
Selected    Rule               What the optimizer is told
=========== ================== ==========================================================
some rows   ``EVALUATED_ONLY`` The measured fitness of these rows, and nothing about the
                               others.
some rows   ``ALL_ROWS``       Every row, with the predicted fitness of the others.
no rows     ``ALL_ROWS``       The predicted fitness of every row. It then proposes
                               another generation in the same iteration.
=========== ================== ==========================================================


What a run expects
------------------

- ``select`` chooses exactly as many rows as ``required_evaluations`` said, or none.
  Positions count from 0, and none may be repeated.
- It may choose none only if the strategy uses a surrogate, and only as often in an
  iteration as ``max_prediction_generations`` says.
- If ``uses_surrogate`` is ``False``, there are no predictions. With ``ALL_ROWS``, every row
  then has to be selected.
- Lower predictions are better, also for a problem that is maximized.
- ``accepts_scores`` says whether the strategy also works with a
  :ref:`classification surrogate <classification-surrogates>`. The predictions are then
  scores times -1, so only their order means something. Set it to ``False`` if the strategy
  uses the values themselves or ``ALL_ROWS``, which would tell the optimizer scores as if
  they were fitness. A run with ``ALL_ROWS`` and such a surrogate ends with an error.
- The arrays are read-only. Copy one before you change it.
- All random numbers come from ``rng`` or ``seed``, which the library supplies. Otherwise a
  run cannot be repeated.
- A strategy only decides. It never calls the optimizer, the surrogate or the problem.

A run checks every selection. If something is wrong, it ends with an error that names the
strategy.


Working with the optimizer
--------------------------

``ask_count`` can ask for more candidates than the optimizer would propose on its own. This
asks for three times as many, and refuses an optimizer that cannot do it:

.. code-block:: python

   return 3 * batch_size, True

With ``False`` instead of ``True``, such an optimizer proposes its usual number.

``check`` gets the number of candidates in each generation and tells whether the optimizer
has groups. If the strategy cannot work with that, raise a ``ConfigurationError`` as above.
The run adds the names of both components to the message.

The strategies of the library show how to use these parts:

======================= =================================================================
File                    What it shows
======================= =================================================================
``preselection.py``     Asking for more candidates, and selecting from groups.
``generation_based.py`` Generations that receive only predictions.
``baseline.py``         A strategy without a surrogate.
======================= =================================================================


Testing it
----------

Some tests run for every strategy, so they find the new one by themselves:

.. code-block:: bash

   uv run pytest tests/unit/contracts/test_strategies.py

They check that it selects as many different rows as it requires. They cannot know which
rows are the right ones, so add a test of your own with predictions you choose by hand.
