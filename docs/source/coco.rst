Comparing with published results
================================

``samabench compare`` says which of your setups is the best one, but not whether the best one is
any good. For the :ref:`test functions of COCO <coco>`, there is an answer: many researchers have
published how their optimizers perform on them.

``samabench compare-coco`` puts your finished runs and published results on one page for the browser,
with numbers and with COCO's own plots. The page is a single file. It needs no other file and no
connection to the internet, so you can move it, send it or keep it.

It needs the extra ``coco``:

.. code-block:: bash

   uv sync --extra surrogates --extra plots --extra coco

``--extra coco`` alone removes the packages of all other extras, if they are installed.


Two commands
------------

.. code-block:: bash

   uv run samabench run configs/ --output output/study --at-once 4
   uv run samabench compare-coco output/study --output output/study.html --published lmm-CMA-ES_auger

#. The first one runs the experiments, see :ref:`many-runs`. Their problem has to be ``bbob``.
#. The second one writes the page. Open ``output/study.html`` in any browser.

``FOLDER...``
   Folders of runs, or folders that contain them at any depth.
``--output FILE``
   The page. Its name ends in ``.html``. Its folder is created if it is missing, and an existing file is
   replaced.
``--published NAME``
   A published result, here an optimizer with a surrogate. COCO downloads it the first time and keeps
   it. A folder with files of COCO works too. The option can be given several times.
``--by PART``
   Which setups are in a picture together: those that differ only in this part, such as ``surrogate``
   or ``optimizer``. The option can be given several times, and every part gets pictures of its own.
   Without it, the page uses the first part in which any setups differ, which is the surrogate if you
   compare surrogates.
``--where PART=VALUE``
   Show only some of the runs, as in :ref:`compare <filters>`. The option can be given several times.

If a run cannot be shown, the command says why, and so does the end of the page. It ends with the exit
code 2 if the values in the files of a run are not those that COCO calculates.

This finds the names of published results:

.. code-block:: python

   import cocopp

   print(cocopp.archives.bbob.find("CMA-ES"))

The beginning or a part of a name is enough if only one result has it.

The same page from Python:

.. code-block:: python

   from samabench.analysis import read_runs
   from samabench.batch import compare_coco

   print(compare_coco(read_runs("output/study"), "output/study.html", published=["lmm-CMA-ES_auger"]))


Which instances to run
----------------------

Every function exists in many copies, its :ref:`instances <coco-instances>`. You choose them in your
configs. A comparison is fair if both sides ran on the same ones, so take those of the published
result. They are usually those that :ref:`COCO names for its year <coco-instances>`. To be sure,
read them:

.. code-block:: python

   import cocopp

   results = cocopp.load(cocopp.archives.bbob.get("lmm-CMA-ES_auger"))
   print(sorted(results[0].instancenumbers))  # 1 to 5 and 31 to 40

One run on each of 15 instances is usual. Several seeds on one instance are allowed: COCO treats
them as repetitions.


What is on the page
-------------------

The menu on the left leads to everything. For every function and number of variables, there are:

**Best values.** A table with one row for each setup and each published result. It has the median
distance of the runs from the best possible value, after up to three numbers of evaluations. Lower is
better. This is an example with invented names and numbers:

===== ======================================= ==== =========== ========= ========= =========
Place Setup                                   Runs Instances   After 100 After 200 After 500
===== ======================================= ==== =========== ========= ========= =========
1     model_a · preselection                  15   1-5, 31-40  30.0      8.00      2.00
2     optimizer_x (published)                 15   1-5, 31-40  20.0      9.00      4.00
3     model_b · preselection                  15   1-5, 31-40  35.0      15.0      6.00
===== ======================================= ==== =========== ========= ========= =========

The evaluations are those for which COCO's files have values: 1, 2, 5, 10, 20, 50 and so on, times the
number of variables. Older files have values after 199 and 501 evaluations instead of 200 and 500, for
example, and the page uses those. A field above the table takes the beginnings of words and hides all other rows: ``mod pre`` leaves the first and the third.

**Pictures.** COCO calls them runtime profiles. Each one has setups that differ in only one part, together
with all published results. Its heading says what the setups have in common. A name has the same colour in
all pictures of a part.

A curve shows which share of the targets a setup has reached after some number of evaluations. A target
is a distance from the best possible value. Higher is better, and so is further to the left. The
evaluations are divided by the number of variables and shown as a power of ten: with 10 variables, 1
means 10 x 10 = 100 evaluations, and 2 means 1000.

**Only the part of a curve up to your budget was measured.** Behind it, COCO goes on with simulated
restarts: it pretends that after a run without success, another run of the same setup starts. With a
budget of 500 evaluations and 10 variables, everything to the right of 1.7 is simulated. The page says where
this is for your runs. The simulation uses random numbers, so this part changes a little every time.

**COCO's tables**, one below each picture. The first row has five targets, from easy to hard, each
with the average number of evaluations that the best optimizer of the year 2009 needed for it. The
rows below say how many times as many each setup needed: 2.0 means twice as many, and 0.5 half as many.
A small number in front, such as .7, is the share of the runs that reached the target, if it was not all
of them. The small numbers behind a value say how far chance could have moved it. ``∞`` means that no run
reached the target. The last column counts the runs that reached the hardest target.

To find a run in ``samabench compare``, take the three numbers: function 21, instance 3 and 10 variables
are the problem ``bbob_f21_i3_d10`` there.


Why the numbers differ from ``samabench compare``
-------------------------------------------------

The tables of COCO and those of ``samabench compare`` count the evaluations until a target is reached, but
in different ways.

**They treat runs without success differently.** Suppose that three runs reach the target after 100, 200
and 300 evaluations, and a fourth one ends after 500 without reaching it:

===================== =============================== ======================================
Program               Calculation                     Result
===================== =============================== ======================================
``samabench compare`` (100 + 200 + 300) / 3           200, next to "3 of 4"
COCO                  (100 + 200 + 300 + 500) / 3     367
===================== =============================== ======================================

Neither of them is wrong. The 200 describes only the successful runs. The 367 answers another
question: how many evaluations does it take on average if you start again after every failure?

**They use different targets.** ``samabench compare`` calculates a target from the results of the
setups that it compares. COCO takes targets that do not depend on your setups, which is why
they fit published results.

**They treat instances differently.** For ``samabench compare``, every instance is a problem of its
own, and the :ref:`average places <average-places>` sum them up. COCO takes the runs on all instances
of a function together, and so does the table with the best values.


What such a comparison cannot say
---------------------------------

* **It compares whole setups.** If a setup is better than a published optimizer, this can be due to
  its surrogate, its strategy or its optimizer. Use :doc:`grouping` to compare the surrogates alone.
* **With 15 runs, small differences are chance.** Other seeds can change the order.
* **The best of many setups looks better than it is.** If you compare 20 setups and look only at the best
  one, a part of its lead is luck. Repeat it with new seeds before you draw a conclusion.
* **It holds for these functions and this budget.** On other functions, or with more evaluations, the
  order can be another one.


COCO's own pages
----------------

COCO has a program of its own, ``cocopp``. It writes many pages with more kinds of plots, among them some
that take all functions together. ``samabench export-coco`` writes your runs in the file format of COCO,
so that ``cocopp`` can read them:

.. code-block:: bash

   uv run samabench export-coco output/study --output output/coco-files
   uv run python -m cocopp --expensive -o output/pages output/coco-files/* lmm-CMA-ES_auger

The folder for ``--output`` has to be new or empty, and ``--where`` works as above. In the second command,
``--expensive`` is COCO's option for problems with few evaluations, and ``-o`` says where the pages go. All
folders and names after that are compared. ``cocopp`` works for a few minutes and prints many warnings
about functions without data.

These pages are made for all 24 functions. If you ran only some of them, the browser shows missing
pictures for the others, and plots that summarize several functions are misleading. ``cocopp`` also cuts long
names, such as ``1:model_a-pr``. The number in front is the position in the command, so ``1`` is the first
folder.

COCO itself writes the files. For this, all candidates of the runs are evaluated once more, which is
quick for these functions. The files of the runs do not change, and the evaluations do not count.

This is an example with invented names. Two setups should have run on 15 instances each:

.. code-block:: text

   Exported 29 runs to output/coco-files

      Folder                                                     Runs    Functions    Variables    Instances
      --------------------------------------------------------------------------------------------------------------
      model_a-preselection-all_measurements-genetic_algorithm      15    21           10           1-5, 31-40
      model_b-preselection-all_measurements-genetic_algorithm      14    21           10           1-5, 31-32, 34-40

   Next: python -m cocopp --expensive -o PAGES output/coco-files/*

   Left out: 40 runs on other problems (rastrigin)

   Uneven:
      model_b-preselection-all_measurements-genetic_algorithm has no run on f21 d10, instance 33

   Refused: output/study/model_b_i33/seed-33
      evaluation 5 is 42.5 in the file, but COCO gives 40.5

``Left out``
   Runs on other problems, and runs that are not finished or have damaged files.
``Uneven``
   A setup has no run on an instance that another setup has, or more runs on one instance than on
   another. Everything is exported. But if a setup has more runs on some of its instances, ``cocopp``
   repeats those on the others, so that every instance counts the same.
``Refused``
   A value in the files of the run is not the one that COCO calculates, for example because
   somebody has changed it. The other runs are exported, and the command ends with the exit code 2.

**Export everything together.** To add runs later, export all of them again to a new folder. The
names of the folders depend on what is exported, as the next section explains.

The names of the setups
~~~~~~~~~~~~~~~~~~~~~~~

``cocopp`` calls a setup by the name of its folder. This name has the surrogate, the strategy, the
archive management and the optimizer, in this order. More is added only if two setups need it:

* the training strategy and the initial design, if the setups differ in them,
* a parameter, if components with the same name differ in it, as in
  ``model_a-preselection-best_measured-max_size-30-genetic_algorithm``.
