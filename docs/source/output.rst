Output files
============

A run writes its records to up to three files in its output folder. Each line is one JSON
object.

=========================== ==================================== =====================
File                        One line per                         Written
=========================== ==================================== =====================
``evaluations.jsonl``       objective evaluation                 by every run
``predictions.jsonl``       candidate the surrogate predicted    with a surrogate only
``surrogate-updates.jsonl`` surrogate fit, done or skipped       with a surrogate only
=========================== ==================================== =====================

.. note::

   Surrogates cannot be configured yet, so runs write only ``evaluations.jsonl`` for now.

The examples below are wrapped and list the fields in reading order. In the files, a
record is always a single line, with its fields in alphabetical order and no spaces
between them.

**Fitness** is the objective value oriented so that lower is always better. It equals the
objective value for a problem that is minimized, and is the negated value for one that is
maximized.


``evaluations.jsonl``
---------------------

.. code-block:: json

   {"evaluation_id": 1, "iteration": 1, "batch_position": 0,
    "candidate": [0.1, -2.3], "objective": 5.3, "fitness": 5.3}

``evaluation_id``
   Number of the measurement within the run, from 1.
``iteration``
   Iteration that made it, from 1.
``batch_position``
   Position among the candidates evaluated in that iteration, from 0.
``candidate``
   The evaluated point.
``objective``
   The value the problem returned.
``fitness``
   The same value as fitness.


``predictions.jsonl``
---------------------

.. code-block:: json

   {"prediction_id": 1, "iteration": 2, "generation": 1, "position": 0,
    "candidate": [0.4, 1.1], "predicted_fitness": 1.37,
    "surrogate_update_index": 0, "evaluation_id": 21}

``prediction_id``
   Number of the prediction within the run, from 1.
``iteration``, ``generation``, ``position``
   Where the candidate was proposed. ``generation`` counts the optimizer's generations
   within the iteration, from 1. ``position`` is the candidate's place in that
   generation, from 0.
``candidate``
   The predicted point.
``predicted_fitness``
   The surrogate's estimate of the candidate's fitness.
``surrogate_update_index``
   The ``update_index`` of the fit that produced the model used here.
``evaluation_id``
   The candidate's measurement in ``evaluations.jsonl``, or ``null`` if the candidate was
   not evaluated.


``surrogate-updates.jsonl``
---------------------------

A fit:

.. code-block:: json

   {"update_index": 0, "iteration": 2, "completed_iterations": 1,
    "objective_evaluations": 20, "mode": "initial_fit", "reason": "initialization",
    "skip_cause": null, "selected_rows": 4, "evaluation_ids": [17, 18, 19, 20],
    "data_hash": "sha256:9f2c…", "features": "unit_cube",
    "targets": {"kind": "standard", "mean": 12.1, "std": 4.0}, "fit_seconds": 0.004}

A fit that was due but skipped, because the surrogate could not use the selected
measurements. The previous model stays in use:

.. code-block:: json

   {"update_index": null, "iteration": 14, "completed_iterations": 13,
    "objective_evaluations": 80, "mode": "skipped", "reason": "every_iteration",
    "skip_cause": "rows lie in a lower-dimensional subspace", "selected_rows": 4,
    "evaluation_ids": [77, 78, 79, 80], "data_hash": "sha256:41d0…",
    "features": "unit_cube", "targets": null, "fit_seconds": null}

``update_index``
   Number of the fit within the run, from 0, or ``null`` for a skipped one.
``iteration``
   Iteration in which the fit was due.
``completed_iterations``, ``objective_evaluations``
   How many of each the run had finished by then.
``mode``
   ``initial_fit`` or ``refit``. For a surrogate that learns in context, which stores the
   measurements instead of training on them, ``context_install`` or ``context_replace``.
   ``skipped`` for a skipped fit.
``reason``
   Why the fit was due: ``initialization``, ``every_iteration`` or ``periodic``.
``skip_cause``
   Why the fit was skipped, otherwise ``null``.
``selected_rows``, ``evaluation_ids``
   How many measurements were selected for the fit, and which ones.
``data_hash``
   SHA-256 of the ids, candidates and fitness values of the selected measurements.
``features``
   How candidates were scaled for the surrogate: ``identity`` (not at all) or
   ``unit_cube`` (each coordinate to the range from 0 to 1).
``targets``
   How fitness values were scaled for the surrogate. ``standard`` subtracts ``mean`` and
   divides by ``std``. ``null`` for a skipped fit.
``fit_seconds``
   Duration of the fit, or ``null`` for a skipped one. It differs between reruns.
