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

This is a part of what it prints for three surrogates. **All results on this page are invented**,
so that you can check every number by hand:

.. code-block:: text

   PROBLEM_1

   Compared after:    100 evaluations
   Setups:            3
   Comparisons:       3 (every setup with every other)
   The same in all:   preselection, best_measured, genetic_algorithm, every_iteration, latin_hypercube


   1. Final results (lower is better)

      Place    surrogate    Runs    Median    Middle half of the runs
      ---------------------------------------------------------------
          1    model_a         5      3.00               2.00 to 4.00
          2    model_b         5      5.00               3.00 to 6.00
          3    model_c         5      12.0               11.0 to 13.0


   2. Is the first setup really better? (model_a against each other one)

      surrogate    Difference    Wins of the first        p    Significant
      --------------------------------------------------------------------
      model_b           +2.00          64% (16/25)    0.516             no
      model_c           +9.00         100% (25/25)    0.024            yes


   3. How often and how fast was the target reached? (target: 5.00, rule: median)

      surrogate    Reached    Average evaluations
      -------------------------------------------
      model_a       4 of 5                     55
      model_b       3 of 5                     30
      model_c       0 of 5                      -

Each setup has five runs, and these are their results:

=========== ======================
Setup       Results of its runs
=========== ======================
``model_a`` 1, 2, 3, 4 and 9
``model_b`` 2, 3, 5, 6 and 7
``model_c`` 10, 11, 12, 13 and 14
=========== ======================

If there are several problems, a table with the :ref:`average places <average-places>` follows
at the end.

``--where PART=VALUE``
   Compare only some of the runs. The option can be given several times, and
   :ref:`filters` explains what it can choose.
``--target RULE``
   How the target of the third table is chosen: ``median``, which is the default, or
   ``weakest``.
``--pairs``
   Add a table that compares every setup with every other. See :ref:`pairs`.
``--times``
   Add a table that shows how long the runs worked. See :ref:`times`.
``--ranking``
   Add a table that says how well the surrogates told good candidates from bad ones. It needs values
   that another command calculates first. See :ref:`ranking`.
``--by PART``
   Compare the values of one part, such as all surrogates, instead of whole setups. This prints other
   tables. See :doc:`grouping`.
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
``Comparisons``
   How many pairs of setups were tested. This number decides how much the
   :ref:`p-values <p-values>` are corrected.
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

**Example.** The five results of ``model_a`` are 1, 2, 3, 4 and 9. The one in the middle is 3, so
this is the median. The middle half goes from 2 to 4. The 9 is a very bad run, but it changes
neither of these numbers. If a limit lies between two results, a value between them is used.

**A better place does not prove that a setup is better.** With other seeds, the order could
be different. In the table above, the medians of ``model_a`` and ``model_b`` are close together and
their ranges overlap. Only ``model_c`` is clearly apart. The second table says how sure this is.

Numbers have three digits, and more if two different medians would look the same otherwise.


Is the first setup really better?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The second table compares the setup with the first place with each other one. Each row names the
other setup:

``Difference``
   The median of the other setup minus the median of the first. If lower is better, "+9.00"
   means that the other setup is worse by 9. If higher is better, the numbers are negative.
``Wins of the first``
   Every run of the first setup is compared with every run of the other one. The better result
   wins, and an equal result is half a win for each side. With 5 runs each, there are 25
   comparisons. "64% (16/25)" means that the first setup won 16 of them. Two equally good
   setups win about 50% each.
``p``
   How well chance alone could explain these wins. See the next section.
``Significant``
   "yes" if p is below 0.05.

**Example.** ``model_a`` is compared with ``model_b``, whose results are 2, 3, 5, 6 and 7:

================= ==================================================== =====
Result of model_a Against the five results of model_b                  Wins
================= ==================================================== =====
1                 Better than all of them                              5
2                 Better than four, equal to one                       4.5
3                 Better than three, equal to one                      3.5
4                 Better than three                                    3
9                 Better than none                                     0
================= ==================================================== =====

Together, these are 16 of 25, or 64%.

**The place and the wins can disagree.** The place comes from the medians alone, while the wins
look at all runs. Suppose that one setup has the results 3, 3, 3, 9 and 9, and another one 1, 2, 4, 5
and 6. The medians are 3 and 4, so the first one has the better place. But it wins only 9 of 25
comparisons, because its two bad runs lose against everything. In such a case, neither of the two
is clearly better.


.. _p-values:

What the p-value says
~~~~~~~~~~~~~~~~~~~~~

Two setups that are equally good almost never have equal results, because chance decides a part
of them. The p-value answers one question: **if both setups were equally good, how often would
the wins be at least as one-sided as they are here?** A small p means that chance hardly
explains the result. By convention, a difference is called significant if p is below 0.05.

It is calculated with the Wilcoxon rank-sum test, which is also called the Mann-Whitney U test:

1. All results of both setups are sorted together. Each gets its rank, from 1 for the lowest.
   Equal results share the average of their ranks.
2. The ranks of the first setup are added up.
3. If both setups were equally good, every way to divide the ranks between them would be equally
   likely. The p-value is the share of all these ways whose sum is at least as far from the
   middle as the real one.

SAMAbench counts all ways and uses no approximation. The test looks only at the order of the
results. It does not matter how they are distributed, and one extremely bad run counts no more
than any other last place.

**Example.** ``model_a`` and ``model_c`` have five runs each. There are 252 ways to give five of the
ten ranks to ``model_a``. It wins every comparison, so its ranks are 1 to 5. Only one other way is as
clear, the one in which ``model_c`` gets these ranks. So p is 2/252 = 0.0079 before the correction
that is explained below.

With three runs each, there are only 20 ways, and the smallest possible p is 2/20 = 0.1. **With
three seeds, no difference can ever be significant**, however large it is.

**Every p in the tables is already corrected.** Of 100 tests between equally good setups, about
five have a p below 0.05 just by chance. The more setups are compared, the more of these false
findings appear. The method of Holm prevents this: the smallest of all p-values is multiplied by
the number of tests, the second smallest by one less, and so on. None becomes smaller than the one
before it, and none is larger than 1. In the example, three pairs were tested, so the 0.0079 becomes
3 x 0.0079 = 0.024.

All pairs of setups count for this, not only those in the table. The setup with the first place was
chosen because of the same results, so it had a chance to win against every other one. This is why
the example is corrected for three tests, although the table shows only two.

**What p does not say:**

* It does not say how large the difference is. With many runs, even a tiny difference is
  significant. Look at the columns ``Difference`` and ``Wins of the first`` for this.
* It belongs to the wins and not to the difference of the medians. If the first setup wins less
  than 50%, a small p speaks for the other setup.
* A large p does not prove that two setups are equally good. Perhaps there are only too few runs.
* 50% wins do not always mean that two setups behave alike. A setup whose runs are either very
  good or very bad wins about half of the comparisons against one that is always in between.
* It holds for this problem, this budget and these parameters, and not in general.

**If no difference can be significant**, a line below the table says so:

.. code-block:: text

   With 5 seeds and 10 comparisons, no difference can be significant.
   Use more seeds, or compare fewer setups that you chose before looking at the results.

With 5 seeds, this happens from 5 setups on, because every pair is a test. More seeds help the
most. A filter also reduces the number of tests, but **choose it before you look at the
results**. If you pick the best and the worst of many setups from a table and compare only these
two, you will often find a "significant" difference, even if all setups are equally good.

**To check a finding**, repeat it with new seeds. Write these runs to another folder and compare
only them, so that the results that gave you the idea do not count again:

.. code-block:: bash

   uv run samabench run configs/ --seeds 11-20 --output output/check
   uv run samabench compare output/check --where surrogate=model_a --where surrogate=model_c


Reaching a target
~~~~~~~~~~~~~~~~~

The final results do not say how fast a setup was. The third table therefore counts how many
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

**Example.** The medians are 3, 5 and 12, so the rule ``median`` gives the target 5. Four runs of
``model_a`` reach it, after 40, 50, 60 and 70 evaluations. The fifth run ends with 9 and never reaches
it. The table shows "4 of 5" and an average of 55.

**Always read both columns together.** The fifth run of ``model_a`` does not change the 55, although it
failed. A setup that reaches the target once, by luck and early, has a very good average. In the
table above, ``model_b`` has the lowest average with 30, but only three of its five runs got there.

**Do not compare these numbers with those of another table.** The target depends on the setups
that are compared. Another filter gives another target.


.. _pairs:

Every setup against every other
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The second table shows only the tests of the first setup. ``--pairs`` adds a table with all of
them:

.. code-block:: text

   4. How often does each setup win against each other one? (wins of the row, and p)

      No.    surrogate            1            2             3
      --------------------------------------------------------
        1    model_a              -    64% 0.516    100% 0.024
        2    model_b      36% 0.516            -    100% 0.024
        3    model_c       0% 0.024     0% 0.024             -

Each column belongs to the setup with this number. A cell shows how often the setup of the row wins
against the setup of the column, and the p-value of this pair. So ``model_b`` wins 36% of the
comparisons with ``model_a``, which wins the other 64%. The p-values are the same as
in the second table. They do not become larger with ``--pairs``, because all pairs are always
corrected for.

The table has one column for every setup. With more than about ten setups, it is wider than most
screens, so choose fewer with ``--where``.


.. _times:

Times
~~~~~

With ``--times``, another table shows how long the runs worked:

.. code-block:: text

   4. How long did the runs take? (milliseconds per evaluation, over the whole run)

      surrogate    Fitting    Predicting    Evaluating
      ------------------------------------------------
      model_a        0.500          1.00          20.0
      model_b         30.0           150          20.0
      model_c         10.0          10.0          20.0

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

**Is a surrogate worth its time?** In the example, ``model_b`` works for 180 milliseconds until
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


.. _ranking:

How well the surrogates ranked candidates
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The tables above say how good a setup is. ``--ranking`` helps to explain why. A surrogate does not
have to predict exact values. It has to tell good candidates from bad ones, so that the
evaluations are spent on the good ones. The table says how well it did that:

.. code-block:: text

   4. How well did the surrogates rank the candidates?

      surrogate    Kendall's tau    Best ones evaluated    At random
      --------------------------------------------------------------
      model_a               0.80               1.0 of 2          0.8
      model_b               0.40               2.0 of 2          0.8
      model_c              -1.00               0.0 of 2          0.8

**First, calculate the missing values.** A run knows the real value of a candidate only if it
evaluated it. To judge a prediction, the real values of the other candidates are needed too. The
evaluated ones alone would mislead, because they are those that the surrogate liked best. This
command calculates what is missing:

.. code-block:: bash

   uv run samabench calculate-fitness output/study
   uv run samabench compare output/study --ranking

It evaluates every candidate that was only predicted, and saves the values to a
:ref:`file of their own <calculated-fitness>` in the folder of each run. Nothing else in the folder
changes, and these values never count as evaluations of the run. ``--ranking`` then reads every
prediction, so ``compare`` takes longer with it.

.. warning::

   **These can be many more evaluations than the run itself made.** A run with ``preselection`` that
   predicts 90 candidates in each iteration and evaluates 10 of them leaves out 80, so the command
   makes about eight evaluations for each one of the run. This is fine for test functions. For an
   expensive problem, it can take much longer than the run. The command prints an estimate when it
   starts. Leave such problems out by giving it only the folders of the others.

``--at-once N``
   Work on several runs at the same time. The default is 1.

After an interruption, the same command continues where it stopped. Before it calculates anything,
it evaluates one candidate of each run again. If the value differs from the saved one, the problem has
changed since the run, for example with another version of a library. The command then leaves this run
out, goes on with the others, and ends with the exit code 2.

``Kendall's tau``
   Whether the predicted order of the candidates is the real one. It takes every pair of candidates
   and asks whether the better prediction belongs to the better candidate. 1 means that all pairs are
   right, 0 that half of them are, as with random predictions, and -1 that all are wrong.
``Best ones evaluated``
   Whether the strategy picked the right candidates. If a run evaluates 10 candidates in each
   iteration, this is how many of them belong to the 10 that were really the best.
``At random``
   How many of the best ones it would have found by picking at random. A surrogate is only useful
   if the number to the left is clearly higher.

**Example.** ``model_a`` predicted five candidates, and the two with the best predictions were
evaluated:

========== ========== =========
Prediction Real value Evaluated
========== ========== =========
10         12         yes
20         35         yes
30         20         no
40         50         no
50         60         no
========== ========== =========

Five candidates make ten pairs. Only one is in the wrong order: 20 was predicted for 35, and 30 for 20.
Kendall's tau is the number of right pairs minus the number of wrong ones, divided by all pairs:
(9 - 1) / 10 = 0.80. Pairs with equal values count for neither side, and the variant tau-b makes up for
them. The two best candidates are those with 12 and 20, and one of them was
evaluated, so it is 1 of 2. Two random picks out of five would find 2 x 2 / 5 = 0.8 of them.

**Both numbers are needed, because they can disagree.** ``model_b`` has a lower tau, but it found
both of the best candidates. It put the three bad ones in the wrong order, which costs nothing, because
none of them was evaluated.

Both are calculated for every iteration. For a run, the table takes the median of all tau values
and the mean of the best ones evaluated. For a setup, it takes the median of its runs.

**Read the numbers with care:**

* A better ranking does not always lead to a better result. The optimizer also needs new candidates
  that are worth finding.
* Compare "Best ones evaluated" only between setups with the same number "At random". To pick 10 of 30
  is easier than to pick 10 of 90.
* With ``individual_based``, the optimizer continues with the predictions of the other candidates, so
  tau says more there.
* With ``preselection`` and ``"selection": "per_group"``, even a perfect surrogate misses some of the
  best, because the strategy picks the best ones of each group and not of all candidates.
* The dash means that there is nothing to say. ``generation_based`` evaluates all candidates of a
  generation or none, so it never picks. A setup without a surrogate has no predictions.

For a surrogate that :ref:`gives scores <classification-surrogates>`, the scores are the predictions,
and a higher one is better. If all predictions in an iteration are equal, there is no order and no tau.
A line below the tables says how often this happened.


.. _average-places:

Average places
~~~~~~~~~~~~~~

If there are at least two problems, one table at the end compares the setups over all of them:

.. code-block:: text

   ALL PROBLEMS

   Problems:          4
   Setups:            3


   1. Average places (1 is the best)

      Average place    surrogate
      --------------------------
               1.25    model_a
               2.25    model_b
               2.50    model_c

      Friedman test: p = 0.174. No clear sign that the setups differ over these 4 problems.
      This does not prove that they are equal.

On each problem, the setups get places by their medians, as in the first table. The number is the
average of these places. ``model_a`` is first on three problems and second on one, so it has
(1 + 1 + 1 + 2) / 4 = 1.25. Objective values cannot be averaged over problems, because the
problem with the largest values would decide everything. Places can, but they do not say whether a
setup won by much or by little.

**Only setups that ran on every problem take part.** Otherwise, a setup that ran only on the easy
problems would have an advantage. The places are given again without the others, so they can differ
from those in the first tables. A line below names the setups that are missing, and the problems
that they did not run on.

**The Friedman test** asks whether the places differ more than chance explains. If all setups were
equally good, every order would be equally likely on each problem. Its p-value is the
probability of average places that are at least as far apart as these:

* If p is below 0.05, the setups are not all equally good. The test does not say which ones
  differ.
* Otherwise, there is no clear sign of a difference. This does not prove that there is none. With
  few problems, the test notices only very clear differences.

The test needs at least three setups and three problems. If there are fewer, a line says so. Its
p-value is an approximation, which is better the more problems there are.


Notes below the tables
~~~~~~~~~~~~~~~~~~~~~~

Some lines appear only if there is something to say. They do not stop the comparison:

**The runs have different budgets**
   How many runs have which budget, and the folders of up to five of the shortest runs. One
   forgotten trial run with a small budget is enough to shorten the whole comparison. Move its
   folder away, or leave it out with ``--where``.
**The setups have different numbers of runs**
   Setups with fewer runs are judged less reliably. Perhaps some runs are still missing.
**There is only one setup**
   The second table is missing, because there is nothing to compare this setup with.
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
``tables``:

========================== ==============================================================
File                       Table
========================== ==============================================================
``rastrigin-results``      The final results on Rastrigin.
``rastrigin-comparison``   The first setup against each other one.
``rastrigin-target``       Reaching the target.
``rastrigin-pairs``        Every setup against every other, with ``--pairs``.
``rastrigin-times``        The times, with ``--times``.
``rastrigin-ranking``      The ranking of candidates, with ``--ranking``.
``average-places``         The average places, if there are at least two problems.
========================== ==============================================================

All names end in ``.tex``. Files with the same names are replaced. Each holds a ``tabular``
environment that needs no extra package:

.. code-block:: latex

   \begin{table}
     \centering
     \input{tables/rastrigin-results}
     \caption{Final results on Rastrigin after 500 evaluations.}
   \end{table}

The first lines of a file are comments that LaTeX does not show. They repeat what stands above
the tables, so you can still find out later how a table was made. In ``average-places.tex``, they
also hold the result of the Friedman test.


Comparing from Python
~~~~~~~~~~~~~~~~~~~~~

``compare`` returns what the command prints:

.. code-block:: python

   from samabench.analysis import compare, read_runs

   comparison = compare(read_runs("output/study"), target="weakest")
   print(comparison)
   comparison.write_latex("output/tables")

``comparison.problems`` holds the tables of each problem, with their rows as text, and
``comparison.all_problems`` the average places. ``pairs=True`` adds the table with every setup
against every other, and ``times=True`` the one with the times.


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

:doc:`plotting` shows how to draw the results, and :doc:`api/analysis` describes all functions and
classes. For the functions of COCO, :doc:`coco` shows how to compare your setups with published
results.
