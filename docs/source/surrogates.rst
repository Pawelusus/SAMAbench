How a run uses a surrogate
==========================

A surrogate predicts the fitness of candidates, so that a strategy can choose which of them
are worth an evaluation. :doc:`configuration` shows a config with a surrogate.
:ref:`Classification surrogates <classification-surrogates>` predict scores instead.

Before the run writes its first file, the surrogate gets ready. ``tabpfn``, for example,
loads its weights. Each iteration after the initial design then has these steps:

#. The strategy says how many evaluations the iteration needs.
#. The optimizer proposes a generation of candidates.
#. The surrogate is fitted, if a fit is due.
#. The surrogate predicts the fitness of every candidate.
#. The strategy selects the candidates to evaluate.
#. The selected candidates are evaluated.
#. The predictions are saved.
#. The optimizer is told the results.


.. _prediction-generations:

Generations with predictions only
---------------------------------

A strategy can also select nothing, as ``generation_based`` does. The optimizer is then told
the predicted fitness of all candidates and proposes the next generation. This repeats until
the strategy selects something. The optimizer can improve its candidates this way without
using the budget.

There are no new measurements in the meantime, so the surrogate is fitted only once in an
iteration, before the first prediction.

Every strategy has a limit for the number of these generations in one iteration,
``max_prediction_generations``. Without it, an iteration might never end. A strategy that
exceeds its limit ends the run with a ``ContractError``.


What the optimizer is told
--------------------------

After the evaluations, the strategy decides which candidates the optimizer learns about:

=========================== =============================================================
Tell rule                   What the optimizer is told
=========================== =============================================================
``TellRule.EVALUATED_ONLY`` The evaluated candidates and their measured fitness.
``TellRule.ALL_ROWS``       Every candidate of the generation, with its measured fitness
                            if it was evaluated and its predicted fitness if not.
=========================== =============================================================

**Example.** The optimizer proposes three candidates with the predicted fitness 5, 2 and 7.
The strategy selects the second, and its measured fitness is 3. With ``EVALUATED_ONLY``,
the optimizer is told about the second candidate and the value 3. With ``ALL_ROWS``, it is
told about all three and the values 5, 3 and 7.


Saved predictions
-----------------

Every prediction is saved in ``predictions.jsonl``, which :doc:`output` describes. Each one
names the evaluation that its candidate received, if any. This is known only after the
evaluations, so all predictions of an iteration are saved together. If the iteration fails,
the ones made until then are still saved.


Fitting the surrogate
---------------------

The class ``SurrogateTrainingController`` looks after the surrogate. In every iteration, it
does this before the first prediction:

1. It asks the :ref:`training strategy <training-strategies>` whether a fit is due.
2. It asks :ref:`archive management <archive-management>` which measurements to use.
3. It scales them, as described below.
4. It asks the surrogate whether it can use them, and fits it.


.. _classification-surrogates:

Classification surrogates
-------------------------

A classification surrogate answers a simpler question than the others: is this candidate
likely to be one of the good ones? It gives every candidate a score, and higher is better.
Only the order of the scores counts. The library has three of them: ``svc``,
``tabicl_classifier`` and ``tabpfn_classifier``. :doc:`components/surrogates` describes them.

Before every fit, the controller decides which of the selected measurements are good. The
surrogate has a setting for this, ``good_share``. With 0.3 and 30 measurements, the 9 with
the lowest fitness are good. If the result is not a whole number, it is rounded, and halves
are rounded up. There is always at least one good and one bad measurement. A measurement can
be good in one fit and bad in a later one, when better ones have been found.

Measurements with the same fitness are either all good or all bad. This can change the
number of good ones. With a share of 0.4, two of five measurements should be good:

============= =============== ===========================================================
Fitness       Good            Why
============= =============== ===========================================================
1, 2, 3, 4, 5 1, 2            The two lowest values.
1, 2, 2, 3, 4 1, 2, 2         The second and the third are equal, so both are good.
1, 2, 2, 2, 2 1               With the value 2, all of them would be good.
2, 2, 2, 2, 2 none            The fit is :ref:`skipped <skipped-fits>`.
============= =============== ===========================================================

A score is not a fitness value, so a run with such a surrogate differs in three ways:

- The strategy may only use the order of the predictions, as ``preselection`` does. It sees
  the scores times -1, so lower is still better. ``individual_based`` and
  ``generation_based`` also tell the optimizer the predictions, where scores would mix with
  measured fitness. The run therefore refuses them.
- The fitness values are not scaled, because the surrogate never sees them. The setting
  ``targets`` has to be ``identity``.
- ``predictions.jsonl`` has the scores in a field of their own, ``predicted_score``.


.. _skipped-fits:

Skipped fits
------------

Some surrogates cannot learn from every set of measurements, for example if all of them lie
on one line. The fit is then skipped with a warning. The previous model stays in use, and
the fit is tried again in the next iteration. If this happens in the first fit, there is no
previous model, and the run ends with a ``ComponentError``.

The warning and ``surrogate-updates.jsonl`` name the cause. Every classification surrogate
has this one:

``all selected measurements have the same fitness``
   None of them is better than the others, so none can count as good.

``rbf`` has four:

``too few distinct rows``
   Too many of the measured candidates are equal.
``rows lie in a lower-dimensional subspace``
   The candidates do not spread in every direction. With two variables, for example, they
   all lie on one line, or almost.
``rows do not determine the polynomial``
   The same for a ``degree`` above 1, which needs more than that: with two variables and
   ``degree`` 2, for example, the candidates must not all lie on one circle.
``the RBF system is singular``
   Some candidates are so close to each other that the equations have no solution.

A run in which fits were skipped ends with one more warning, also if the run fails. It goes
to standard error, after the last file is written:

.. code-block:: text

   WARNING: the surrogate was NOT refitted in 9 of 50 due fits (longest streak: 6). Those
   predictions came from an older model. See surrogate-updates.jsonl.

The same numbers are in ``surrogate_fits``, in the snapshots, in ``final.json`` or
``failed.json``, and in what ``run_experiment`` returns.

There is also a warning if the budget ran out right after the initial design, because then
the surrogate was never used:

.. code-block:: text

   WARNING: the surrogate was never used. The budget (22) ran out after the initial
   design (20).


Scaling
-------

Many models work better with small numbers, so there are two choices for what the surrogate
gets to see:

============== ============= ==========================================================
What           Choice        What the surrogate sees
============== ============= ==========================================================
Candidates     ``identity``  The candidates as they are.
\              ``unit_cube`` Every variable scaled to the range from 0 to 1.
Fitness values ``identity``  The values as they are.
\              ``standard``  The values minus their mean, divided by their standard
                             deviation.
============== ============= ==========================================================

Predictions are always scaled back. Outside the controller, there is only one kind of
fitness.

For ``rbf``, scaling the fitness values makes no difference. Scaling the candidates does,
unless all variables have equally wide ranges and ``smoothing`` is 0.

``kriging`` needs ``unit_cube``, because the default limits of its lengths are meant for
variables from 0 to 1. It always scales the fitness values itself, so the choice for them makes no
difference.

For ``random_forest``, scaling the candidates makes no difference.
