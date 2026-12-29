Output files
============

A run writes all its files into one folder, the ``output_dir`` of its config:

=========================== =============================================================
File                        Content
=========================== =============================================================
``resolved-config.json``    The config that the run used, with every parameter.
``provenance.json``         Seeds, software, hardware, all settings of the surrogate, start
                            and end time.
``evaluations.jsonl``       Every objective evaluation.
``predictions.jsonl``       Every prediction, for a run with a surrogate.
``surrogate-updates.jsonl`` Every surrogate fit, for a run with a surrogate.
``snapshots/``              The progress after every few iterations.
``final.json``              The result of a completed run.
``failed.json``             Why a run failed.
=========================== =============================================================

``samabench calculate-fitness`` can add one more file after the run,
:ref:`calculated-fitness.jsonl <calculated-fitness>`.

A folder with neither ``final.json`` nor ``failed.json`` belongs to a run that is still
going or was killed.

If the run is one of :ref:`many <many-runs>`, its folder also holds two files from the command
that started it:

=========================== =============================================================
File                        Content
=========================== =============================================================
``how-it-ran.json``         How many runs worked at the same time (``runs_at_once``), and
                            how many threads each could use (``threads``). The measured
                            times depend on both.
``run.log``                 What the run printed: its summary, or why it failed.
=========================== =============================================================


.. _used-parameters:

Which parameters a run used
---------------------------

Two files answer this together:

``resolved-config.json``
   Every parameter of every component, such as the optimizer and the surrogate. If a config
   leaves a parameter out, its default is here. With ``{"population_size": 10}`` for
   ``differential_evolution``, for example, this file has:

   .. code-block:: json

      {"crossover_rate": 0.9, "population_size": 10, "scale_factor": 0.5}

``provenance.json``
   Every setting of the surrogate's model, in ``surrogate.settings``. Most surrogates use the
   model of another library, which has more settings than a config can change. They are here
   under the names of that library. See :ref:`provenance`.

Optimizers have no other settings than their parameters.


Record files
------------

The three files that end in ``.jsonl`` hold the records of a run. Each line is one JSON
object.

=========================== ==================================== =====================
File                        One line per                         Written
=========================== ==================================== =====================
``evaluations.jsonl``       objective evaluation                 by every run
``predictions.jsonl``       candidate the surrogate predicted    with a surrogate only
``surrogate-updates.jsonl`` surrogate fit, done or skipped       with a surrogate only
=========================== ==================================== =====================

The examples below are wrapped and list the fields in reading order. In the files, a
record is always a single line, with its fields in alphabetical order and no spaces
between them.

**Fitness** is the objective value oriented so that lower is always better. It equals the
objective value for a problem that is minimized, and is the negated value for one that is
maximized.


``evaluations.jsonl``
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {"evaluation_id": 1, "iteration": 1, "batch_position": 0,
    "candidate": [0.1, -2.3], "objective": 5.3, "fitness": 5.3}

``evaluation_id``
   Number of the measurement within the run, from 1.
``iteration``
   Iteration that made it, from 1. The first iteration is the initial design.
``batch_position``
   Position among the candidates evaluated in that iteration, from 0.
``candidate``
   The evaluated point.
``objective``
   The value the problem returned.
``fitness``
   The same value as fitness.


``predictions.jsonl``
~~~~~~~~~~~~~~~~~~~~~

.. code-block:: json

   {"prediction_id": 1, "iteration": 2, "generation": 1, "position": 0,
    "candidate": [0.4, 1.1], "predicted_fitness": 1.37,
    "predicted_score": null, "surrogate_update_index": 0, "evaluation_id": 21}

``prediction_id``
   Number of the prediction within the run, from 1.
``iteration``, ``generation``, ``position``
   Where the candidate was proposed. ``generation`` counts the optimizer's generations
   within the iteration, from 1. ``position`` is the candidate's place in that
   generation, from 0.
``candidate``
   The predicted point.
``predicted_fitness``
   The surrogate's estimate of the candidate's fitness. Lower is better. It is ``null`` for
   a :ref:`classification surrogate <classification-surrogates>`.
``predicted_score``
   The score that a classification surrogate gave the candidate. Higher is better. It is
   ``null`` for every other surrogate.
``surrogate_update_index``
   The ``update_index`` of the fit that produced the model used here.
``evaluation_id``
   The candidate's measurement in ``evaluations.jsonl``, or ``null`` if the candidate was
   not evaluated.


.. _calculated-fitness:

``calculated-fitness.jsonl``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No run writes this file. ``samabench calculate-fitness`` adds it later, because
:ref:`the ranking of candidates <ranking>` needs it. It has one line for every prediction whose
candidate was not evaluated:

.. code-block:: json

   {"prediction_id": 2, "fitness": 4.7}

``prediction_id``
   The prediction in ``predictions.jsonl``.
``fitness``
   The real fitness of its candidate. It was calculated after the run, so the run did not know it, and
   it does not count as an evaluation.


``surrogate-updates.jsonl``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
   divides by ``std``. ``identity`` does not scale, so both numbers are ``null``. For a
   skipped fit, the whole field is ``null``.
``fit_seconds``
   Duration of the fit, or ``null`` for a skipped one. It differs between reruns.


Reports
-------

Snapshots, ``final.json`` and ``failed.json`` sum up the run at one moment. Each is written
in one step, so it is either complete or missing. ``schema`` names the format of the file.


Snapshots and ``final.json``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A snapshot is written after every ``snapshot_interval`` iterations, and is named after the
last of them, such as ``snapshots/snapshot-000002.json``. ``final.json`` has the same
fields, and ``stop_reason`` in addition.

.. code-block:: json

   {
     "schema": "samabench.observational-output.v2",
     "kind": "final",
     "resumable": false,
     "timestamp_utc": "2026-12-26T21:14:03.512345+00:00",
     "experiment": {
       "name": "sphere",
       "seed": 7,
       "objective_direction": "minimize",
       "problem": "sphere",
       "space": "continuous_space",
       "initial_design": "latin_hypercube",
       "optimizer": "random_search",
       "strategy": "baseline",
       "surrogate": null,
       "training_strategy": null,
       "archive_management": null
     },
     "progress": {
       "completed_iterations": 3,
       "objective_evaluations": 10,
       "evaluation_budget": 12,
       "best_measured": {"evaluation_id": 6, "iteration": 2, "candidate": [0.4],
                         "objective": 0.16, "fitness": 0.16}
     },
     "results_file": "evaluations.jsonl",
     "predictions_file": null,
     "surrogate_updates_file": null,
     "optimizer_diagnostics": {"batch_size": 3},
     "evaluation_seconds": 0.000088,
     "surrogate_fits": null,
     "surrogate_seconds": null,
     "stop_reason": "budget"
   }

``kind``
   ``periodic`` for a snapshot, ``final`` for the final result.
``resumable``
   Always ``false``: a run cannot be continued from this file.
``experiment``
   What the run is about: its name and seed, the objective direction and the component of
   each role. The last three are ``null`` without a surrogate.
``progress``
   The completed iterations, the objective evaluations made and allowed, and the best
   measurement so far. Its ``evaluation_id`` is the one in ``evaluations.jsonl``.
``results_file``, ``predictions_file``, ``surrogate_updates_file``
   The files with the records. The last two are ``null`` without a surrogate.
``optimizer_diagnostics``
   What the optimizer says about its own state.
``evaluation_seconds``
   How long all objective evaluations took together, including any that failed. It differs
   between reruns.
``surrogate_fits``
   How many fits were ``done`` and ``skipped``, and the ``longest_skip_streak``, the most
   fits skipped in a row. ``null`` without a surrogate.
``surrogate_seconds``
   How long all fits (``fit``) and all predictions (``predict``) took. ``null`` without a
   surrogate. It differs between reruns.
``stop_reason``
   Why the run ended. ``budget`` means that the next iteration would not fit into the
   evaluation budget.


``failed.json``
~~~~~~~~~~~~~~~

.. code-block:: json

   {
     "schema": "samabench.failed-run.v2",
     "kind": "failed",
     "resumable": false,
     "failed_at_utc": "2026-12-26T21:14:03.512345+00:00",
     "issue_code": "COMPONENT_ERROR",
     "message": "the optimizer's tell raised RuntimeError: no memory",
     "notes": [],
     "experiment_name": "sphere",
     "completed_iterations": 3,
     "objective_evaluations": 40,
     "evaluation_budget": 100,
     "last_completed_snapshot": "snapshots/snapshot-000002.json",
     "results_file": "evaluations.jsonl",
     "evaluation_seconds": 0.00033,
     "surrogate_fits": null,
     "surrogate_seconds": null
   }

``issue_code``, ``message``
   What went wrong. The code is the same for every error of its kind.
``notes``
   Problems that came up while the failure was handled.
``completed_iterations``
   Iterations that were complete. Lines in ``evaluations.jsonl`` with a higher
   ``iteration`` belong to the one that failed.
``last_completed_snapshot``
   The last snapshot, relative to the output folder, or ``null`` if there is none.


.. _provenance:

Provenance
----------

``provenance.json`` records what a run depended on, so that it can be repeated and
explained later. It is written when the run starts, and gets its end time when the run
ends.

=================================== =====================================================
Field                               Content
=================================== =====================================================
``experiment.config_sha256``        SHA-256 of the content of ``resolved-config.json``.
                                    The order of the keys does not matter.
``experiment.seed``                 The seed from the config.
``experiment.streams``              The random numbers of each role: its own ``seed``,
                                    and the ``spawn_key`` that sets it apart from the
                                    other roles.
``experiment.source``               The Git commit of SAMAbench, and whether its code had
                                    uncommitted changes. ``null`` outside a repository.
``experiment.started_utc``,         Start and end. The end is ``null`` for a run that is
``experiment.ended_utc``            still going or was killed.
``software.python``                 Version and kind of Python.
``software.packages``               The version of every installed package, SAMAbench
                                    included.
``surrogate``                       Which model the surrogate is, with all its settings,
                                    as shown below. ``null`` without a surrogate.
``hardware``                        Operating system and its kernel, model and number of
                                    processors. ``gpu`` is always ``null`` for now.
``threads``                         The variables that limit the threads, ``null`` where
                                    not set, and in ``blas`` the libraries that calculate
                                    with matrices, each with its number of threads.
=================================== =====================================================

For ``rbf``, for example, ``surrogate`` holds:

.. code-block:: json

   {"family": "rbf", "model_id": "cubic", "revision": "1.18.1", "backend": "scipy",
    "device": "cpu", "precision": "float64", "uses_in_context_learning": false,
    "settings": {"degree": 1, "epsilon": 1.0, "kernel": "cubic", "neighbors": null,
                 "smoothing": 0.0}}

``family``, ``model_id``, ``revision``
   The kind of model, the exact model and its version. For ``rbf``, these are the shape of
   its functions and the version of SciPy.
``backend``, ``device``, ``precision``
   The library that calculates, the hardware it uses, and the kind of numbers.
``uses_in_context_learning``
   Whether the model stores the measurements and reads them at every prediction, instead of
   being trained on them.
``settings``
   Every setting of the model, also those that a config cannot change. The names are those of
   the library in ``backend``, or of the packages ``tabicl`` and ``tabpfn``. The value
   ``auto`` means that the library decides by itself.

Each role has random numbers of its own. If two configs differ only in their optimizer, for
example, both start with the same initial design.
