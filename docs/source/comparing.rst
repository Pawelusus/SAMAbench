Comparing runs
==============

One run says little about an algorithm, because chance decides a part of its result. A
comparison therefore needs :ref:`many runs <many-runs>`: every algorithm with several seeds.
This page explains which runs belong together, and how to read them from Python.


Runs, setups and problems
-------------------------

Three words are used for everything that is compared:

**Setup**
   Everything a run chooses about the algorithm. It has the six parts below.
**Problem**
   What is optimized, together with the search space. Sphere with 10 variables and Sphere
   with 20 are two problems, and so are two different ranges of the variables.
**Run**
   One problem, one setup and one seed.

Objective values of different problems are never compared. On the same problem, the runs of a
setup differ only in their seeds, so together they show how good the setup is and how much
its results vary.

====================== ==================================================================
Part of a setup        What belongs to it
====================== ==================================================================
``surrogate``          The sections ``surrogate`` and ``normalization`` of the config, and
                       the exact model that was used.
``strategy``           The section with the same name. This also holds for the parts below.
``archive_management`` Which measurements each fit uses.
``optimizer``          What proposes the candidates.
``training_strategy``  When the surrogate is fitted again.
``initial_design``     What chooses the first candidates.
====================== ==================================================================

**Two runs have the same setup if all six parts are equal, with all their parameters.**
``rbf`` with ``smoothing`` 0 and ``rbf`` with ``smoothing`` 0.1 make two setups. The name of the
experiment does not matter, and neither do these settings:

* the seed, the output folder and the snapshot interval,
* the evaluation budget, because a run with a larger budget begins with the same evaluations,
* the ``device`` of a surrogate, because it decides how long a run takes and not what is
  calculated.

A run without a surrogate has the surrogate ``none``. Its training strategy and its archive
management are ``none`` as well.


Reading runs
------------

``read_runs`` takes one or more folders and finds every run in them, however deep it lies:

.. code-block:: python

   from samabench.analysis import read_runs

   found = read_runs("output/study")
   for run in found.runs:
       print(run.setup.surrogate.name, run.seed, run.best_objectives[-1])

``run.objectives`` has the objective value of every evaluation in order.
``run.best_objectives`` has the best value found so far after each of them, so its last value
is the result of the run. "Best" means the highest value if the problem is maximized.

This example shows the median result of each surrogate on each problem:

.. code-block:: python

   from collections import defaultdict
   from statistics import median

   results = defaultdict(list)
   for run in found.runs:
       names = run.problem.name, run.setup.surrogate.name
       results[names].append(run.best_objectives[-1])
   for names, values in results.items():
       print(*names, len(values), "runs, median", median(values))

It is correct only if the setups differ in nothing but the surrogate. To group by the whole
setup, use ``run.problem, run.setup`` instead of the names.


Runs that cannot be used
~~~~~~~~~~~~~~~~~~~~~~~~

A setup that fails on difficult seeds would look better if these runs were left out without
a word. ``found.unusable`` therefore lists every folder without a usable result:

.. code-block:: python

   for run in found.unusable:
       print(run.folder, run.reason)

=========================== =============================================================
Reason                      What happened
=========================== =============================================================
``failed: ...``             The run failed. The text is the message from ``failed.json``.
``unfinished``              The run was stopped or killed, or is still going.
``ended before it began``   ``samabench run`` started it, but it ended before it had
                            written its config, for example because the weights of its
                            model were missing. Its setup is unknown.
``... cannot be used``      The named file is missing or damaged, or has the format of an
                            older version.
=========================== =============================================================

``samabench run`` moves unfinished runs to a folder that ends in ``-unfinished`` before it
repeats them. If you read the folder above both, these old attempts are listed too, although
the repeated runs may be finished.


Runs that are found twice
~~~~~~~~~~~~~~~~~~~~~~~~~

If the same results were copied, or an experiment was repeated in another folder, a run can
be there more than once. It must not count twice, because the results would then look more
certain than they are. Two folders hold the same run if the problem, the setup and the seed
are equal:

============================================= ===========================================
Their evaluations                             What counts
============================================= ===========================================
Identical                                     One of them.
One has only the first evaluations of the     The longer one.
other
Different                                     The one that started last, with a warning.
============================================= ===========================================

``run.repeated_in`` and ``run.differs_in`` name the folders that do not count. ``found.notes``
sums this up as text:

.. code-block:: python

   for note in found.notes:
       print(note)

Different evaluations mean that something else has changed, such as the version of a package
or of SAMAbench. Look at ``provenance.json`` in both folders to find out what it was.


Choosing runs with filters
--------------------------

``filter_runs`` keeps only some of the runs:

.. code-block:: python

   from samabench.analysis import filter_runs

   chosen = filter_runs(found, ["strategy=preselection", "surrogate=rbf"])

It returns the same kind of object as ``read_runs``. There are three kinds of filters:

=========================== =============================================================
Filter                      Keeps
=========================== =============================================================
``PART=VALUE``              Setups with this component, such as ``surrogate=rbf``.
``PART.PARAMETER=VALUE``    Setups in which a component has this parameter, such as
                            ``archive_management.max_size=30``.
``problem=NAME``            Runs on this problem. Its parameters work too, as in
                            ``problem.dimension=10``.
=========================== =============================================================

**Filters with the same text before the** ``=`` **are alternatives. All others must match
together:**

=========================================== =============================================
Filters                                     Keep
=========================================== =============================================
``surrogate=rbf``, ``surrogate=svc``        Every run with ``rbf`` or ``svc``.
``surrogate=rbf``, ``strategy=baseline``    Nothing, because ``baseline`` uses no
                                            surrogate. This is an error.
``archive_management=best_measured``,       Only ``best_measured`` with 30 measurements.
``archive_management.max_size=30``          The second filter alone also keeps other
                                            rules with 30.
=========================================== =============================================

Values are written as in a config, but text needs no quotation marks:
``surrogate.class_weight=null``. Some parameters of the surrogate come from another place, and
their names say which one: ``surrogate.normalization.features``,
``surrogate.normalization.targets`` and ``surrogate.provenance.model_id``. For the problem, the
bounds of the search space are ``problem.space.lower`` and ``problem.space.upper``.

A filter that matches no run is an error, and the message lists what was found. This also
helps against misspelled names:

.. code-block:: text

   no run has surrogate=rfb; the values found are: none, rbf

Unusable runs are filtered in the same way. Those whose setup is unknown always stay in the
list, because they could belong to the runs you chose.


Reference
---------

.. autofunction:: samabench.analysis.read_runs

.. autofunction:: samabench.analysis.filter_runs

.. autoclass:: samabench.analysis.FoundRuns
   :no-members:

.. autoclass:: samabench.analysis.Run
   :no-members:

.. autoclass:: samabench.analysis.UnusableRun
   :no-members:

.. autoclass:: samabench.analysis.Setup
   :no-members:

.. autoclass:: samabench.analysis.Component
   :no-members:

.. autoexception:: samabench.errors.ComparisonError
   :no-members:
