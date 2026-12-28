Comparing runs
==============

One run says little about an algorithm, because chance decides a part of its result. A
comparison therefore needs :ref:`many runs <many-runs>`: every algorithm with several seeds.
This page explains which runs belong together, how to compare them with ``samabench
compare``, and how to read them from Python.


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


The command
-----------

``samabench compare`` takes one or more folders, finds every run in them and prints tables for
each problem:

.. code-block:: bash

   uv run samabench compare output/study

This is a part of what it prints for six surrogates on Rastrigin with 10 variables:

.. code-block:: text

   RASTRIGIN

   Compared after:    500 evaluations
   Setups:            6
   Filter:            strategy=preselection
   The same in all:   preselection, best_measured, genetic_algorithm, every_iteration, latin_hypercube


   1. Final results (lower is better)

      Place    surrogate            Runs    Median    Middle half of the runs
      -----------------------------------------------------------------------
          1    tabicl_classifier      10      26.1               22.0 to 36.6
          2    tabicl                 10      27.3               18.1 to 32.3
          3    tabpfn                 10      28.6               24.3 to 32.7
          4    tabpfn_classifier      10      31.3               26.6 to 34.6
          5    svc                    10      32.3               26.5 to 38.5
          6    rbf                    10      45.4               41.8 to 47.8


   2. How often and how fast was the target reached? (target: 29.9, rule: median)

      surrogate            Reached    Average evaluations
      ---------------------------------------------------
      tabicl_classifier    6 of 10                    386
      tabicl               7 of 10                    345
      tabpfn               5 of 10                    294
      tabpfn_classifier    4 of 10                    413
      svc                  5 of 10                    410
      rbf                  1 of 10                    453

``--where PART=VALUE``
   Compare only some of the runs. The option can be given several times, and
   :ref:`filters` explains what it can choose.
``--target RULE``
   How the target of the second table is chosen: ``median``, which is the default, or
   ``weakest``.
``--times``
   Add a table that shows how long the runs worked. See :ref:`times`.
``--latex FOLDER``
   Also write every table to a file for LaTeX. See :ref:`latex-tables`.

The command only reads. It ends with the exit code 0, or with 2 and a message if there is
nothing to compare.


What stands above the tables
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``Compared after``
   All runs on a problem are compared after the same number of evaluations. This is the
   smallest budget among them. If one run had 100 evaluations and all others 500, only the
   first 100 evaluations of every run count, and a line below the tables says so.
``Setups``
   How many setups have runs on this problem.
``Filter``
   What was chosen with ``--where``.
``The same in all``
   The components that all setups share. They have no column in the tables.

Every part in which the setups differ has a column of its own, with the name that ``--where``
uses. Parameters are shown only if two components would look the same without them, as in
``best_measured(max_size=30)`` and ``best_measured(max_size=50)``. The same holds for problems:
Sphere with 10 and with 20 variables are called ``sphere(dimension=10)`` and
``sphere(dimension=20)``. Only :ref:`COCO's functions <coco>` always show their numbers:
``bbob_f21_i3_d10`` is function 21, instance 3, with 10 variables.


Final results
~~~~~~~~~~~~~

The result of a run is the best objective value it has found. The first table sums up the
results of all runs of a setup:

``Place``
   The order of the medians. Setups with equal medians share the average of their places: two
   setups that are both second and third get the place 2.5.
``Runs``
   How many runs count. "8 (2 left out)" means that two more runs exist, but cannot be used,
   for example because they failed. The other columns know only the 8 that worked, so be
   careful: a setup that fails on difficult seeds looks better than it is.
``Median``
   Half of the runs were better than this value, and half were worse. A single very bad run
   hardly changes it, which is why it is used here and not the mean.
``Middle half of the runs``
   The best quarter of the runs is better than the first value, and the worst quarter is worse
   than the second one. A wide range means that the result depends much on chance. If higher
   is better, it is the other way round.

**Example.** Setup A has three runs with the results 1, 3 and 8, and setup B has 2, 4 and 5.
Lower is better. The medians are 3 and 4, so A has the first place. The middle half of A goes
from 2 to 5.5, that of B from 3 to 4.5. (With so few runs, the limits lie between two results:
2 is halfway between 1 and 3.) A is a little better, but B is more reliable.

**A better place does not prove that a setup is better.** With other seeds, the order could
be different. In the table above, the first five medians are close together and their ranges
overlap. Only ``rbf`` is clearly apart.

Numbers have three digits, and more if two different medians would look the same otherwise.


Reaching a target
~~~~~~~~~~~~~~~~~

The final results do not say how fast a setup was. The second table therefore counts how many
evaluations the runs needed to find a value that is at least as good as a target. The target is
calculated from the first table:

=========== =============================================================================
Rule        Target
=========== =============================================================================
``median``  The median of the column "Median". This is the default.
``weakest`` The worst value in the column "Median". This target is easier, so more runs reach
            it, and more numbers in the last column can be compared.
=========== =============================================================================

``Reached``
   How many of the runs reached the target. The initial design counts too. Predictions of a
   surrogate do not.
``Average evaluations``
   The mean number of evaluations until the target was reached, **only of the runs that
   reached it**. If there are none, it is a dash.

**Example.** In the example with A and B, the rule ``median`` gives the target 3.5, halfway
between the medians 3 and 4. Two runs of A reach it, the first one after 20 evaluations and the
second one after 40. The third run ends with 8 and never reaches it. The table shows "2 of 3" and
an average of 30.

**Always read both columns together.** The third run of A does not change the 30, although it
failed. A setup that reaches the target once, by luck and early, has a very good average. In the
table above, ``tabpfn`` has the lowest average with 294, but only half of its runs got there.

**Do not compare these numbers with those of another table.** The target depends on the setups
that are compared. Another filter gives another target.


.. _times:

Times
~~~~~

With ``--times``, a third table shows how long the runs worked. This example compares two
surrogates on ``cantilever_beam``, with three runs of 100 evaluations each:

.. code-block:: text

   3. How long did the runs take? (milliseconds per evaluation, over the whole run)

      surrogate    Fitting    Predicting    Evaluating
      ------------------------------------------------
      rbf           0.0127       0.00586          21.6
      tabicl          24.5           156          19.8

``Fitting``
   The time in which the surrogate was fitted to measurements. It is a dash without a
   surrogate.
``Predicting``
   The time in which the surrogate predicted candidates. It is a dash without a surrogate.
``Evaluating``
   The time in which the problem calculated objective values. It says "not saved" if the runs
   were made with a version of SAMAbench that did not save it yet.

Each number is the total time of a run, divided by the number of its evaluations. The table
shows the median of the runs. Runs without a saved time do not count for it. The time in which
the optimizer and SAMAbench itself worked is not included.

**Is a surrogate worth its time?** In the example, ``tabicl`` works for 180 milliseconds until
the next candidate is evaluated, and the evaluation takes only 20. In the same time, a run
without a surrogate could evaluate ten candidates. If one evaluation took a minute, the 180
milliseconds would not matter, and only the number of evaluations would count.

**The time of an evaluation is not the same during the whole run.** The initial design uses no
surrogate, and a surrogate is slower the more measurements it uses. A run with 1000 evaluations
can therefore have other times per evaluation than one with 100. The times always belong to the
whole run, even if the other tables compare only its first evaluations.

**Times can be compared only if the runs worked under the same conditions.** If they did not,
the lines below the tables name every difference:

======================= =================================================================
Condition               Why it matters
======================= =================================================================
``budget``              See above.
``processor``           A faster one needs less time.
``device``              Where the surrogate calculates, such as ``cpu``.
``runs at once``        Runs that work at the same time slow each other down.
``threads``             How many threads each run could use.
======================= =================================================================

The last two are ``unknown`` for a run that was started without ``--output``. To measure times
that can be compared, run all setups with one command. The computer should do nothing else in
the meantime.


Notes below the tables
~~~~~~~~~~~~~~~~~~~~~~

Some lines appear only if there is something to say. They do not stop the comparison:

**The runs have different budgets**
   How many runs have which budget, and the folders of up to five of the shortest runs. One
   forgotten trial run with a small budget is enough to shorten the whole comparison. Move its
   folder away, or leave it out with ``--where``.
**The setups have different numbers of runs**
   Setups with fewer runs are judged less reliably. Perhaps some runs are still missing.
**The times cannot be compared directly**
   Only with ``--times``. The runs worked under different :ref:`conditions <times>`. The line
   says how many setups had which one.
**Left out**
   Every run that cannot be used, with :ref:`the reason <unusable-runs>`. An old attempt is not
   listed if the same run was finished later.
**Runs found more than once**
   See :ref:`runs-found-twice`.
**The runs were made with different versions**
   The runs used different versions of SAMAbench, of a package that calculates something, or
   of the weights of a model. The line says how many setups used which version. If the setups
   differ in this way, a difference in their results may come from the software. It is worse
   if there is more than one version within a setup. Repeat the older runs in this case.
**The code of SAMAbench had uncommitted changes**
   Nobody can find out later which code made these runs.


.. _latex-tables:

Tables for LaTeX
~~~~~~~~~~~~~~~~

With ``--latex tables``, the command also writes one file for each table into the folder
``tables``, such as ``rastrigin-results.tex`` and ``rastrigin-target.tex``, and
``rastrigin-times.tex`` with ``--times``. Files with the same names are replaced. Each holds a ``tabular`` environment that needs no extra package:

.. code-block:: latex

   \begin{table}
     \centering
     \input{tables/rastrigin-results}
     \caption{Final results on Rastrigin after 500 evaluations.}
   \end{table}

The first lines of a file are comments that LaTeX does not show. They repeat what stands above
the tables, so you can still find out later how a table was made.


Comparing from Python
~~~~~~~~~~~~~~~~~~~~~

``compare`` returns what the command prints:

.. code-block:: python

   from samabench.analysis import compare, read_runs

   comparison = compare(read_runs("output/study"), target="weakest")
   print(comparison)
   comparison.write_latex("output/tables")

``comparison.problems`` holds the tables of each problem, with their rows as text.
``times=True`` adds the table with the times.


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
``run.evaluation_seconds`` and ``run.surrogate_seconds`` have the times of the whole run.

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


.. _unusable-runs:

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
the repeated runs may be finished. ``samabench compare`` ignores an attempt in that case.


.. _runs-found-twice:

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


.. _filters:

Choosing runs with filters
--------------------------

Filters keep only some of the runs. On the command line, each one is an option ``--where``:

.. code-block:: bash

   uv run samabench compare output/study --where strategy=preselection --where surrogate=rbf

In Python, ``filter_runs`` does the same:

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
                            ``problem.dimension=10``. For COCO's functions,
                            ``problem=bbob`` keeps all of them and
                            ``problem=bbob_f21_i3_d10`` only one.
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

.. autofunction:: samabench.analysis.compare

.. autoclass:: samabench.analysis.Comparison
   :members: write_latex

.. autoclass:: samabench.analysis.comparison.ProblemComparison
   :no-members:

.. autoclass:: samabench.analysis.tables.Table
   :no-members:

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
