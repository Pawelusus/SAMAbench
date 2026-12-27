Components
==========

These components come with SAMAbench. A :doc:`config <configuration>` chooses one per role,
by name and with its parameters:

.. code-block:: json

   {"name": "latin_hypercube", "parameters": {"size": 20}}

To add a component of your own, see :doc:`extending`.


Search spaces
-------------

``continuous_space``
   Every variable is a number between two bounds, the bounds included.

   ``lower``, ``upper``
      Two lists with one bound per variable. Each lower bound is below its upper one.


Problems
--------

``sphere``
   Minimizes the sum of squares of all variables. The best value is 0, where every variable
   is 0.

   ``dimension``
      The number of variables, at least 1. The search space needs just as many.

A problem also names the search space it is normally used with. For ``sphere``, that is a
``continuous_space`` from -5 to 5 in every variable.


Initial designs
---------------

An initial design chooses the candidates that are evaluated first, before the optimizer
proposes any. All designs have one parameter:

``size``
   The number of candidates, at least 1.

=================== =====================================================================
Name                How it chooses
=================== =====================================================================
``uniform``         Every candidate is random and independent of the others. By chance,
                    some regions get many candidates and others none.
``latin_hypercube`` The range of every variable is cut into ``size`` equal parts, and
                    each part is used exactly once.
``sobol``           A Sobol sequence, which fills the space evenly. ``size`` has to be a
                    power of two, such as 16 or 32.
=================== =====================================================================


Optimizers
----------

``random_search``
   Draws every candidate at random and ignores all results. It shows how much better a real
   optimizer is than chance.

   ``batch_size``
      The number of candidates it proposes at a time, at least 1. The default is 1.


Strategies
----------

``baseline``
   Every proposed candidate gets an objective evaluation. It uses no surrogate and has no
   parameters.


.. _training-strategies:

Training strategies
-------------------

.. note::

   Surrogates cannot be configured yet, so no config can choose a training strategy or
   archive management for now.

A surrogate is a model that predicts how good a candidate is. It learns from the
measurements. As the run makes more of them, it can be fitted again. The training strategy
decides when. The first fit always happens in iteration 2, right after the initial design.
:doc:`surrogates` explains the whole process.

======================== ================================================================
Name                     When the surrogate is fitted again
======================== ================================================================
``every_iteration``      In every iteration.
``periodic_evaluations`` After ``every`` new measurements.
``periodic_iterations``  After ``every`` iterations.
======================== ================================================================

``every``
   A whole number from 1. Only the two periodic strategies have it.

Fitting less often saves time, which matters for a slow surrogate. In return, the
predictions do not use the newest measurements.


.. _archive-management:

Archive management
------------------

Archive management selects the measurements that each fit uses:

========================= ===============================================================
Name                      Measurements it selects
========================= ===============================================================
``all_measurements``      All of them.
``most_recent``           The newest ones.
``best_measured``         The ones with the best values.
``nearest_to_candidates`` The ones closest to the candidates that are predicted next. All
                          variables count equally, however wide their range is.
========================= ===============================================================

``max_size``
   The number of measurements to select, at least 1. If there are fewer, all are used.
   ``all_measurements`` does not have it.

With fewer measurements, a fit is faster, and the surrogate describes one part of the
search space instead of all of it. Which part that is depends on the rule.
