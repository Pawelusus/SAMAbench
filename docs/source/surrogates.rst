How the surrogate is trained
============================

.. note::

   Runs do not use a surrogate yet. This part is ready, but nothing calls it.

A surrogate predicts the fitness of candidates, so that a strategy can choose which of them
are worth an evaluation. The class ``SurrogateTrainingController`` looks after it. In every
iteration, it does this before the first prediction:

1. It asks the :ref:`training strategy <training-strategies>` whether a fit is due.
2. It asks :ref:`archive management <archive-management>` which measurements to use.
3. It scales them, as described below.
4. It asks the surrogate whether it can use them, and fits it.


Skipped fits
------------

Some surrogates cannot learn from every set of measurements, for example if all of them lie
on one line. The fit is then skipped with a warning. The previous model stays in use, and
the fit is tried again in the next iteration. If this happens in the first fit, there is no
previous model, and the run ends with a ``ComponentError``.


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
