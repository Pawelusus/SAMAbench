How a run uses a surrogate
==========================

A surrogate predicts the fitness of candidates, so that a strategy can choose which of them
are worth an evaluation. :doc:`configuration` shows a config with a surrogate.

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


.. _skipped-fits:

Skipped fits
------------

Some surrogates cannot learn from every set of measurements, for example if all of them lie
on one line. The fit is then skipped with a warning. The previous model stays in use, and
the fit is tried again in the next iteration. If this happens in the first fit, there is no
previous model, and the run ends with a ``ComponentError``.

The warning and ``surrogate-updates.jsonl`` name the cause. ``rbf`` has three:

``too few distinct rows``
   Too many of the measured candidates are equal.
``rows lie in a lower-dimensional subspace``
   The candidates do not spread in every direction. With two variables, for example, they
   all lie on one line, or almost.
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
