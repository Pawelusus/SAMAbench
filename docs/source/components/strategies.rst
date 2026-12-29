Strategies
==========

A strategy decides which of the proposed candidates are evaluated, and what the optimizer is
told. All of them except ``baseline`` need a :doc:`surrogate <surrogates>`.


``baseline``
------------

Every proposed candidate gets an objective evaluation. It uses no surrogate and has no
parameters.


``individual_based``
--------------------

The surrogate predicts the fitness of all proposed candidates, and only those with the
best predictions are evaluated. The optimizer is told about all of them: the measured
fitness of the evaluated ones, and the predicted fitness of the others.

``evaluations_per_iteration``
   The number of candidates to evaluate in each iteration. At least 1, and at most as
   many as the optimizer proposes.

With fewer evaluations per iteration, the same budget lasts for more iterations. In
return, the optimizer relies more on predictions, which can be wrong.


``preselection``
----------------

The optimizer proposes several times as many candidates as usual. The surrogate predicts
the fitness of all of them, and only those with the best predictions are evaluated. The
optimizer is told only about the evaluated ones, so it never sees a prediction. This is
the only strategy that also works with
:ref:`classification surrogates <classification-surrogates>`.

``screening_factor``
   How many times as many candidates the optimizer proposes as usual, at least 1. With a
   factor of 3, a genetic algorithm with a population of 10 proposes 30.
``selection``
   ``global`` selects the best of all proposed candidates. ``per_group`` selects the best
   of each group of related candidates, so that no group can take all the places.
``evaluations_per_iteration``
   The number of candidates to evaluate in each iteration, at least 1 and at most as many
   as are proposed. ``global`` needs it. For ``per_group``, the optimizer decides it, so
   it must be left out.

In ``genetic_algorithm``, a group is the children of the same parents. ``per_group``
evaluates two children of every pair of parents and one of every other parent, which
makes ``population_size`` evaluations in each iteration. With a factor of 1 that is every
candidate, as with ``baseline``. In ``differential_evolution``, a group is the children of
one parent. ``per_group`` evaluates one of them for each parent, which also makes
``population_size`` evaluations. With ``global``, a parent stays as it is if none of its
children is evaluated. ``random_search`` has no groups, so it works only with ``global``.


``generation_based``
--------------------

The optimizer works with predictions for some generations, and then all candidates of one
generation are evaluated. This repeats until the budget is used up.

``controlled_every``
   One in this many generations is evaluated, at least 1. With 3, two generations receive
   only predictions before each evaluated one. With 1, every generation is evaluated, as
   with ``baseline``.

The generations from one evaluation to the next form one iteration, which
:ref:`prediction-generations` describes. They cost no evaluations, but the optimizer can
move far away from the measured candidates in the meantime, where predictions are often
wrong.
