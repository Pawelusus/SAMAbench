Plotting runs
=============

``samabench plot`` draws the results of finished runs into a PDF. Runs, setups and problems are the
same as in ``samabench compare``, so read :doc:`comparing` first.


Installing matplotlib
---------------------

Plots need one more package, matplotlib, from the extra ``plots``:

.. code-block:: bash

   uv sync --extra surrogates --extra plots

Name every other extra that you use as well, because uv removes the packages of all extras that you
leave out. Everything else in SAMAbench works without matplotlib.


The command
-----------

.. code-block:: bash

   uv run samabench plot output/study --kind curves --output plots/curves.pdf

``--kind KIND``
   What to draw: :ref:`curves <plot-curves>`, :ref:`boxes <plot-boxes>`,
   :ref:`times <plot-times>`, :ref:`ranking <plot-ranking>` or a :ref:`heatmap <heatmap>`. This
   option is required.
``--output FILE``
   The PDF. Its folder is created if it is missing, and an existing file is replaced. This option is
   required.
``--where PART=VALUE``
   Draw only some of the runs. The option can be given several times and works as in
   :ref:`compare <filters>`.
``--rows PART``, ``--columns PART``
   The two parts of the setup that a :ref:`heatmap <heatmap>` compares. It needs both, and no other
   kind has them.
``--best PART``
   Show only the best setup for each value of a part, such as each surrogate. See
   :ref:`fewer-setups`.
``--split PART``, ``--plots-per-page N``
   Give each value of a part a plot of its own, and choose how many of them are on a page. See
   :ref:`fewer-setups`.
``--landscape``
   Turn the pages, so that they are wider than high. See :ref:`plot-pages`.
``--horizontal``
   Draw boxes that lie, with their names over them. See :ref:`plot-boxes`.
``--bands``
   Shade the middle half of the runs in :ref:`curves <plot-curves>`.
``--first-evaluation N``
   Start the :ref:`curves <plot-curves>` at this evaluation instead of the first one.
``--value-scale SCALE``, ``--evaluation-scale SCALE``
   Choose linear or logarithmic axes. See :ref:`plot-scales`.


.. _plot-pages:

The pages
---------

**Each problem starts on a new page**, in alphabetical order. A page has one plot. With ``--split``
there are more plots, and ``--plots-per-page`` says how many of them can share a page.

**All plots in a PDF have the same size**, also if the last page has fewer plots or if a legend is
short. The rest of such a page stays empty.

A page is 16 cm wide and 22.4 cm high. This is the text on an A4 page with margins of 2.5 cm,
without two lines for a caption. In this size, the text of the plots has 10 points, so do not make
them smaller in a document. With more than 12 setups, the legend has 8 points. If the names of the
setups need more room than that, the page gets higher.

The text in the plots stays text, so it can be searched. In LaTeX, choose a page by its number:

.. code-block:: latex

   \includegraphics[page=2]{plots/curves.pdf}

With ``--landscape``, the page is 22.4 cm wide and 16 cm high. This gives curves more room from left
to right. In a document, such a page has to be turned, for example with ``sidewaysfigure`` from the
LaTeX package ``rotating``.


.. _plot-curves:

Curves
------

``--kind curves`` shows how the setups got to their results.

Horizontal axis
   The number of objective evaluations. Predictions of a surrogate do not count. As in ``compare``,
   the plot ends at the smallest budget among the runs on this problem.
Line
   One for each setup: the median of the best objective values that its runs had found by then. It
   ends at the "Median" in the table of ``compare``.
Shaded area around a line, only with ``--bands``
   The middle half of the runs: a quarter of the runs was better than this area, and a quarter was
   worse. It shows how much the runs of a setup differ from each other, although only their seeds
   are different. If it is wide, the result depends much on chance. The areas cover each other if a
   plot has more than two or three setups, so they are left out by default. :ref:`plot-boxes` show
   the same for the final results of many setups.

Number at the end of a line
   The number of the setup in the legend below the plot. The best setup has number 1.

**Example.** A setup has two runs with the objective values 4, 2, 9 and 8, 6, 9. The best values so
far are 4, 2, 2 and 8, 6, 6, so the line goes through 6, 4 and 4. The shaded area ends between 3 and
5, because the runs ended at 2 and 6.

**Look for lines that cross.** A setup that is better after 100 evaluations can be worse after 500.
Which one to choose then depends on how many evaluations you can afford.

**Look at the end alone if the lines are too close there.** The first evaluations improve the value
most, so they take up most of the plot. With ``--first-evaluation 300``, the plot starts at
evaluation 300, and the axis with the objective values fits to the rest. Differences look larger in
such a plot, so show the one with all evaluations too.


.. _plot-boxes:

Boxes
-----

``--kind boxes`` shows the final results of all runs. The best setup is on the left, and the number
below a box is the number of the setup in the legend.

Dot
   The result of one run. The dots of a setup are side by side only to keep equal results
   apart.
Box
   The middle half of the runs, as in the table of ``compare``.
Black line in the box
   The median: half of the runs were better, and half were worse. The setups are sorted by it.
Thin lines
   They reach from the box to the best and to the worst run.

**Example.** Five runs of a setup ended at 1, 2, 3, 4 and 9. The box reaches from 2 to 4, its black
line is at 3, and the thin lines reach to 1 and 9. The setup usually ends near 3, but one run was
much worse.

Compare whole boxes, not only the medians. If the boxes of two setups overlap much, the order could
be different with other seeds. The dots show what a box hides: whether a single run was much worse
than all others, or whether the results fall into two groups.

With ``--horizontal``, the boxes lie and the best setup is at the top. The name of each setup stands
over its box, so there is no legend. With more than 12 setups on a page, the names stand on the left.


.. _plot-times:

Times
-----

``--kind times`` shows how long the runs worked for one evaluation. The numbers are the same as in
``compare --times``, and :ref:`times` explains what they include and when they can be compared.

Each bar has up to three pieces: fitting the surrogate (dark blue), predicting with it (light blue),
and evaluating the problem (yellow). The number at its end is their sum in milliseconds. A star
behind it means that the runs did not save how long the evaluations took, so this piece is missing.

The setup with the best result is at the top. A long bar at the bottom therefore belongs to a setup
that is slow and not good either.


.. _plot-ranking:

Ranking
-------

``--kind ranking`` shows how well the surrogates told good candidates from bad ones, and whether they
got better or worse during the run. :ref:`ranking` explains both numbers. As there,
``samabench calculate-fitness`` has to calculate the missing values first.

There are two pages where the other kinds have one:

1. Kendall's tau, which compares the predicted order of the candidates with the real one.
2. The share of the best candidates that were evaluated. The dotted line is what a random choice would
   reach. If strategies choose from different numbers of candidates, each has a dotted line of its
   own.

Horizontal axis
   The number of objective evaluations, as in :ref:`plot-curves`. The values that
   ``calculate-fitness`` calculated do not count.
Point
   One tenth of the run. The point at 300 of 500 evaluations stands for the iterations that ended after
   251 to 300. It is the median of the runs, and each run is summed up as in the table of
   ``compare --ranking``. Single iterations would differ too much to see anything.

The first point is missing if the initial design takes the first tenth, because nothing is predicted
there. A setup without a surrogate has no line. ``generation_based`` has none on the second page,
because it never chooses between candidates.

**Look for lines that fall.** Late in a run, the candidates can be so similar that it gets harder to
tell them apart. A surrogate whose line reaches the dotted one no longer helps to choose.


Heat maps
---------

``--kind heatmap`` is different from the other kinds. It does not show setups on one problem, but the
average places of all combinations of two parts over all problems, in a single plot. It is
explained together with the groups that it compares, on :ref:`another page <heatmap>`. The rest of this
page is about the other kinds.


Telling the setups apart
------------------------

Names show only the parts in which the setups differ. In ``curves``, ``boxes`` and ``ranking``, every
setup also has a look of its own:

============================================= ===================================================
Part of the setup                             What shows it
============================================= ===================================================
``surrogate``                                 Colour, 12 different ones
``strategy``                                  Style of the line, 8 different ones
``optimizer``                                 Filling of the marker, 6 different ones: full, empty,
                                              or one of four halves
``archive_management``, ``training_strategy`` Shape of the marker, 12 different ones. Every
and ``initial_design``                        combination of the three has its own.
============================================= ===================================================

The surrogates of SAMAbench have the same colour in every plot. If you compare two variants of one,
such as ``rbf`` with two values of ``smoothing``, only the first has the usual colour. The other gets
a free one. So does a surrogate of your own, unless you :ref:`give it a colour <surrogate-colour>`.

If all lines on a page have the same strategy, they are solid, because the style would tell nothing.

**If all setups have the same surrogate, every setup has a colour of its own.** Its line and its
marker still show the strategy, the optimizer and the rest.

If a part has more values than there are looks for it, the looks start again, and two lines can look
the same. The numbers at their ends still tell them apart, and the command says when this happens.


.. _fewer-setups:

Fewer setups in a plot
----------------------

A plot with 40 setups is hard to read. There are three ways to show fewer.

**Only the best ones.** ``--best`` keeps one setup for each value of a part: the one with the best
median. This compares the surrogates, each in the setup that suits it best:

.. code-block:: bash

   uv run samabench plot output/study --kind curves --output plots/best.pdf \
       --best surrogate --split optimizer

There is one plot for each optimizer, and each plot has one line for each surrogate. The best setup
is chosen again in every plot, so a surrogate can stand there with another strategy than in the plot
before. Its name says which one.

The setup is chosen by the same results that the plot shows. The best of many setups was partly just
lucky, so the plot shows it a little better than it is. The more setups there were to choose from,
the larger this effect is. Say in the caption that the plot shows the best setup of each surrogate.

**Several plots.** ``--split`` gives each value of a part a plot of its own:

.. code-block:: bash

   uv run samabench plot output/study --kind curves --output plots/by-strategy.pdf \
       --split strategy --plots-per-page 2

``--plots-per-page`` is the largest number of plots on a page, and it is 1 by default. With three
strategies and ``--plots-per-page 2``, the first page has two plots and the second page has one.
Plots on the same page have the same scale and one legend for all, so they are easy to compare. The
numbers in this legend are the order in the first plot. From four plots on, they stand in two
columns, or in up to three with ``--landscape``.

``--split`` can be given several times. With ``--split strategy --split archive_management``, each
combination of the two has a plot. The value stands in the title and not in the names. If all setups
have the same one, nothing is split.

**Only some of the runs.** ``--where`` is the best choice if you know what you want to show. This
compares the neural surrogates that predict values with those that only tell good candidates from
bad ones. Everything else is the same, because classifiers only work with ``preselection``:

.. code-block:: bash

   uv run samabench plot output/study --kind curves --output plots/neural.pdf \
       --where surrogate=tabicl --where surrogate=tabicl_classifier \
       --where surrogate=tabpfn --where surrogate=tabpfn_classifier \
       --where strategy=preselection --where optimizer=genetic_algorithm \
       --split archive_management


.. _plot-scales:

Linear and logarithmic axes
---------------------------

On a linear axis, equal distances mean equal differences: from 100 to 90 is as far as from 20 to 10.
On a logarithmic one, they mean equal factors: from 100 to 10 is as far as from 10 to 1. It shows
differences between small values that a linear axis hides next to large ones.

``--value-scale`` is for the axis with the objective values in ``curves`` and ``boxes``:

========== ======================================================================================
Value      Axis
========== ======================================================================================
``auto``   Logarithmic if all values on a page are above 0 and the largest is at least 100 times
           the smallest. Otherwise linear. This is the default.
``linear`` Always linear.
``log``    Always logarithmic. This is an error if a value is 0 or below, because such an axis cannot
           show it.
========== ======================================================================================

``--evaluation-scale`` is for the axis with the evaluations in ``curves``. It is ``linear`` by
default. ``log`` gives the first evaluations more room, as in the plots of COCO.

``times`` and ``ranking`` always have linear axes. On a logarithmic one, the lengths of the pieces of a
bar would mean nothing, and Kendall's tau can be below 0.


What the command prints
-----------------------

The command prints the same notes as ``compare``, such as runs that were left out or different
budgets. **They are not in the PDF.** Say in the caption of a plot how many runs each setup has, and
what was left out.

It ends with the exit code 0, or with 2 and a message if nothing could be drawn.


Plotting from Python
--------------------

``plot`` does the same as the command and returns the notes:

.. code-block:: python

   from samabench.analysis import filter_runs, plot, read_runs

   found = filter_runs(read_runs("output/study"), "strategy=preselection")
   for note in plot(found, "boxes", "plots/boxes.pdf", split="optimizer"):
       print(note)

For a plot of another kind, ``run.best_objectives`` is the curve of one run. See :doc:`comparing`.
