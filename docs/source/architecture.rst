How a run works
===============

A run is a loop: propose candidates, evaluate some of them, learn from the results. The
class ``ManagedAlgorithm`` drives this loop. The other parts only answer its questions.


The parts
---------

=================== =====================================================================
Part                Its job
=================== =====================================================================
Problem             Calculates the objective value of a candidate. This is the expensive
                    step that a surrogate is meant to save.
Search space        Knows which candidates are allowed.
Initial design      Chooses the first candidates, before anything is known.
Optimizer           Proposes new candidates, and learns from the results.
Strategy            Decides which of the proposed candidates are evaluated.
Training controller Fits the surrogate and predicts with it, if the run has one.
Measured archive    Remembers every evaluated candidate and its value.
Run writer          Saves what happens.
=================== =====================================================================

Only the managed algorithm calls the problem. No evaluation can therefore be forgotten in
the count or in the archive. There are two exceptions, both after a run, and neither changes its
result:

* ``samabench calculate-fitness`` evaluates candidates that the run only predicted, to :ref:`judge the
  predictions <ranking>`. These values are in a file of their own and are not part of the run.
* ``samabench compare-coco`` and ``samabench export-coco`` evaluate all candidates of a run again, so
  that COCO can write :doc:`files of its own <coco>`.


The loop
--------

The first iteration evaluates the initial design:

#. The initial design chooses its candidates.
#. Every one of them is evaluated.
#. The optimizer is told the best ones, as many as it proposes at a time.

Every later iteration has the same steps:

#. The strategy says how many evaluations the iteration needs. If they do not fit into the
   rest of the budget, the run ends.
#. The optimizer proposes a generation of candidates.
#. The strategy selects the candidates to evaluate.
#. The selected candidates are evaluated.
#. The optimizer is told their fitness.

With a surrogate, there are a few more steps. :doc:`surrogates` describes them.

**Example.** With a budget of 50, an initial design of 20 candidates and an optimizer that
proposes 8 at a time, the ``baseline`` strategy evaluates all 8. After the initial design,
three iterations fit: 20 + 3 x 8 = 44. A fourth would need 52 evaluations, so the run ends
and 6 stay unused.

**Fitness** is the objective value oriented so that lower is always better. For a problem
that is maximized, it is the negated objective value. Optimizers and strategies only see
fitness, so they never have to know the direction. There is one exception: with a
:ref:`classification surrogate <classification-surrogates>`, the strategy sees scores times
-1. Lower is better there too.


When something goes wrong
-------------------------

Candidates are evaluated one at a time, and each value is saved before the next evaluation
starts. A crash therefore loses at most the evaluation that was running.

If the problem fails for one candidate, the others of that iteration are still evaluated
and saved. Then the run ends, and the error names every candidate that failed.

Everything a component returns is checked before it is used. There are three kinds of
errors:

=================== =====================================================================
Error               Meaning
=================== =====================================================================
``ObjectiveError``  The problem failed, or did not return one finite number.
``ComponentError``  Another part, such as the optimizer, raised an error.
``ContractError``   A part returned something it is not allowed to, such as a candidate
                    outside the search space.
=================== =====================================================================

A managed algorithm runs only once. To repeat a run, build a new one.
