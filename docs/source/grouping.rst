Comparing one part of the setup
===============================

``samabench compare`` ranks whole setups. With two surrogates and three strategies, that is up to six
setups on each problem, and the table says which one of the six is the best. It does not say
**which surrogate is better in general**, or which strategy. ``--by`` answers this question, and a
:ref:`heat map <heatmap>` shows two parts at once.

Read :doc:`comparing` first. It explains what runs, setups, problems, wins and p-values are.


Groups, values and places
-------------------------

A surrogate can only be judged if everything else is equal. If ``model_a`` ran with a good strategy
and ``model_b`` with a bad one, the better result of ``model_a`` says nothing about the surrogates.
Therefore, SAMAbench compares only setups that differ in nothing but the chosen part.

**Value**
   What a part can be, such as one surrogate. The parameters count too: ``best_measured`` with 30
   measurements and ``best_measured`` with 50 are two values of ``archive_management``.
**Group**
   All setups on one problem that are equal in every other part. A group has at most one setup for
   each value.
**Place**
   The order of the values in a group, by the medians of their runs. The best one has place 1, and
   equal medians share the average of their places.

**Example.** Three surrogates ran on two problems. ``model_a`` and ``model_b`` ran with two
strategies, and ``model_c`` only with ``preselection``. Everything else was the same. **These results
are invented**, so that you can check every number on this page by hand. Lower is better:

============= ==================== ============= ============= =============
Problem       Strategy             ``model_a``   ``model_b``   ``model_c``
============= ==================== ============= ============= =============
``problem_1`` ``individual_based`` 1, 2, 3       5, 6, 7       no runs
``problem_1`` ``preselection``     2, 4, 6       3, 5, 7       8, 9, 10
``problem_2`` ``individual_based`` 100, 300, 500 200, 400, 600 no runs
``problem_2`` ``preselection``     500, 600, 700 100, 200, 300 400, 800, 900
============= ==================== ============= ============= =============

Every row is a group, so there are four. In the first one, the medians are 2 and 6, so ``model_a``
has place 1 and ``model_b`` has place 2.


The command
-----------

.. code-block:: bash

   uv run samabench compare output/study --by surrogate

.. code-block:: text

   BY SURROGATE

   Compared:          the values of surrogate, in setups that are equal in all other parts
   Compared after:    100 evaluations
   Problems:          problem_1, problem_2
   The same in all:   best_measured, genetic_algorithm, every_iteration, latin_hypercube


   1. Average places by surrogate, regression (4 of 4 groups)

      Average place    surrogate
      --------------------------
               1.25    model_a
               1.75    model_b


   2. Average places by surrogate, all together (2 of 4 groups, all with strategy=preselection)

      Average place    surrogate
      --------------------------
               1.50    model_a
               1.50    model_b
               3.00    model_c


   3. How often does the first win against the second in the same group?

      First      Second     Groups    Wins of the first        p    Ahead in
      ----------------------------------------------------------------------
      model_a    model_b         4          58% (21/36)    0.591      3 of 4
      model_a    model_c         2          83% (15/18)    0.180      2 of 2
      model_b    model_c         2         100% (18/18)    0.015      2 of 2


   4. How often does the first win on each problem?

      First      Second       problem_1     problem_2
      -----------------------------------------------
      model_a    model_b    83% (15/18)    33% (6/18)
      model_a    model_c     100% (9/9)     67% (6/9)
      model_b    model_c     100% (9/9)    100% (9/9)


   There is no table for the classification surrogates alone: there is only one

``--by`` takes any of the six parts: ``surrogate``, ``strategy``, ``archive_management``,
``optimizer``, ``training_strategy`` or ``initial_design``. These tables replace the normal ones, so
``--by`` cannot be combined with ``--target``, ``--pairs``, ``--times`` or ``--ranking``. ``--where``
and ``--latex`` work as :doc:`always <comparing>`. The LaTeX files have names such as ``by-surrogate-pairs.tex``.


Average places
--------------

The first tables show the average of the places that a value has in the groups. ``model_a`` is first in
three of the four groups and second in the last one, so it has (1 + 1 + 1 + 2) / 4 = 1.25.

**Only groups that have all values of the table count.** Otherwise, a surrogate that ran only in
groups with weak opponents would have an advantage. The title says how many groups were used, and
what they have in common that not all groups have. In the example, only the two groups with
``preselection`` have all three surrogates.

If no group has all values, there is no such table. A line says so and names the values that the
fullest group lacks. The comparison of every two values, which is explained below, is still there.

**Up to three tables for surrogates.** Surrogates are of two kinds. Regression surrogates predict
the objective value of a candidate. Classification surrogates only tell good candidates from bad ones,
which is enough for ``preselection`` but not for the other strategies. A single table for all of them
would therefore leave out every group with another strategy. So ``--by surrogate`` shows:

1. the regression surrogates alone,
2. the classification surrogates alone,
3. all of them together.

**A table is left out if it would say nothing new**: if there is only one surrogate of this kind, or if
it would use the same groups as the table with all surrogates. A line gives the reason. Which kind a
surrogate has is read from the predictions that its runs saved. All other parts have one table.

**Places say nothing about distances.** With ``preselection``, ``model_a`` is only slightly better on
``problem_1``, but every run of ``model_b`` is better on ``problem_2``. In the second table, both have
1.50. The next tables show more.


Every two values
----------------

The third table compares every two values in **all groups that have both**, so it can use more groups
than the average places. The value that won more often stands first.

``Groups``
   How many groups have both values.
``Wins of the first``
   In each group, every run of the first value is compared with every run of the second one, as in
   ``compare``. The wins of all groups are added up. Runs of different groups are never compared.
``p``
   How well chance alone could explain these wins. Below 0.05, a difference is called significant.
``Ahead in``
   In how many groups the first value won more than half of the comparisons.

**Example.** ``model_a`` wins 9, 6, 6 and 0 of the 9 comparisons with ``model_b`` in the four groups.
Together, these are 21 of 36, or 58%. It won more than half of them in three groups.

The fourth table shows the wins on each problem. It is left out if there is only one problem.

**Always look at the problems too.** ``model_a`` wins 83% on ``problem_1`` and only 33% on
``problem_2``. The 58% hide this: opposite results cancel each other out. A number close to 50% can
mean that two values are equally good everywhere, or that each of them is much better on a part of the
problems.

**The p-value** comes from the same :ref:`test <p-values>` as in the normal tables, for all groups
together: if both values were equally good, every way to divide the ranks of a group between them
would be equally likely. In the example, each group has 20 ways to divide six runs, so the two groups with
``model_b`` and ``model_c`` have 20 x 20 = 400 ways. ``model_b`` won every comparison, and only the
opposite is as clear. So p is 2/400 = 0.005. Three pairs were tested, and the method of Holm makes
it 3 x 0.005 = 0.015.

With three runs, a single group can never show a significant difference. Several groups together can,
as here. If there is only one group, p is the same as in the normal tables.

Two values that are in no group together cannot be compared. A line below the tables names them. A
value that is never in a group with any other one is left out, and a line says this too. This happens
to runs without a surrogate, for example, because they also have another strategy.


What the result means
---------------------

**Use** ``--by`` **for questions about one part**, such as "does it matter which surrogate I choose?" or
"are more measurements better?" Use ``compare`` without it to find the best setup for a problem.
The best surrogate on average does not have to be a part of the best setup.

**It holds for the groups that were compared**, and not for problems in general. If three of four
problems are smooth, a value that is good on smooth problems wins. A problem with more groups also
has more influence on the result.

**Many groups are not many problems.** Groups on the same problem often have similar results. A small p
says that the difference is no accident of the seeds. It does not say that the difference would be
the same on other problems.

**A part can depend on another one.** Perhaps ``model_a`` is the better one with one strategy, and
``model_b`` with another. To see this, compare the surrogates for one strategy at a time:

.. code-block:: bash

   uv run samabench compare output/study --by surrogate --where strategy=preselection

Choose such filters before you look at the results. A heat map shows all strategies in one picture.


.. _heatmap:

Heat maps
---------

A heat map shows how well every combination of two parts works. It needs matplotlib, which
:doc:`plotting` explains:

.. code-block:: bash

   uv run samabench plot output/study --kind heatmap --output plots/heatmap.pdf \
       --rows surrogate --columns strategy

For the example, it has these numbers:

=========== ==================== ================
Surrogate   ``individual_based`` ``preselection``
=========== ==================== ================
``model_a`` 1.5                  3.0
``model_b`` 3.5                  2.0
``model_c``                      5.0
=========== ==================== ================

Rows and columns
   The values of the two parts that ``--rows`` and ``--columns`` name. The row and the column with the
   best cell come first.
Group
   All setups on one problem that are equal in every part except these two. In the example, there is one
   group for each problem.
Cell
   The average place of a combination. In each group, **all combinations are ranked together**, not
   only those in the same row. On ``problem_1``, the medians are 2 and 4 for ``model_a``, 6 and 5
   for ``model_b``, and 9 for ``model_c``, so the places are 1, 2, 4, 3 and 5. On ``problem_2``,
   ``model_a`` has the places 2 and 4 with the same two strategies. The averages are 1.5 and 3.0.
Colour
   The darker a cell is, the better is the combination.
Empty cell
   There are no runs with this combination that can be compared, as for ``model_c`` with
   ``individual_based``.

Only groups that have all combinations of the heat map count. The text below it says how many these are,
what they have in common, and which places are possible. If no group has all of them, the command
ends with a message that names the missing ones. Choose fewer values with ``--where`` then.

**What to look for.** If the same row is dark in every column, this surrogate is a good choice with
any strategy. If the dark cells change their row from column to column, the two parts depend on each
other. In the example, ``model_a`` is better with ``individual_based``, and ``model_b`` with
``preselection``. So the question "which surrogate is better?" has no answer without the strategy.

**What it does not say.** Like all places, the numbers do not show how large a difference is or whether
chance explains it. Use ``--by`` for this. Places also depend on what else was compared, so do not
compare the numbers of two heat maps.

The page is as wide as all others and only as high as the rows need. ``--landscape`` makes it wider.
All other options of ``plot`` are for the other kinds.


From Python
-----------

.. code-block:: python

   from samabench.analysis import compare, plot, read_runs

   found = read_runs("output/study")
   comparison = compare(found, by="surrogate")
   print(comparison)
   comparison.write_latex("tables")

   plot(found, "heatmap", "plots/heatmap.pdf", rows="surrogate", columns="strategy")

``comparison.all_problems.tables`` has the tables, and ``comparison.problems`` is empty.
