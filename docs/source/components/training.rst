What a surrogate learns from
============================

Two components belong only to a run with a surrogate. The training strategy decides when it is
fitted, and archive management decides which measurements it gets. :doc:`../surrogates` shows
where in a run this happens.


.. _training-strategies:

Training strategies
-------------------

As a run makes more measurements, the surrogate can be fitted again. The training strategy
decides when. The first fit always happens in iteration 2, right after the initial design.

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
