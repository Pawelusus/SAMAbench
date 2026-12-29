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

Four problems are functions that take almost no time to calculate. All of them are
minimized, and their best value is 0:

============== ============= ============================================================
Name           Best point    What makes it hard
============== ============= ============================================================
``sphere``     0 everywhere  Nothing. It is the sum of squares of all variables, a smooth
                             bowl.
``rastrigin``  0 everywhere  The same bowl, covered with waves. There is a local optimum
                             near every point whose variables are whole numbers.
``ackley``     0 everywhere  Many shallow waves on an almost flat area, with a steep hole
                             around the best point.
``rosenbrock`` 1 everywhere  A curved valley. It is easy to find, but falls only slowly
                             towards the best point.
============== ============= ============================================================

``dimension``
   The number of variables, at least 1, or at least 2 for ``rosenbrock``. The search space
   needs just as many.

A problem also names the search space it is normally used with. For these four, that is a
``continuous_space`` with the same bounds in every variable:

============== ====== =======
Name           Lowest Highest
============== ====== =======
``sphere``     -3     7
``rastrigin``  -3     7
``ackley``     -3     7
``rosenbrock`` -5     10
============== ====== =======

The best point is never in the middle of its space, because an optimizer that tends towards
the middle would then look better than it is. If you set other bounds in the
:doc:`config <configuration>`, avoid the middle too.

.. _cantilever-beam:

A cantilever beam
~~~~~~~~~~~~~~~~~

``cantilever_beam`` is an engineering problem. A plate twice as long as high is fixed at its
left edge, and a force pulls down at the middle of its right edge. The plate is almost empty.
Where should three bars of material go, so that it bends as little as possible?

Each bar has five variables, which makes 15. The first five describe the first bar, and so
on. The unit of length is the height of the plate:

=============================================== ====== =======
Variable                                        Lowest Highest
=============================================== ====== =======
Middle of the bar, along the plate              0      2
Middle of the bar, up the plate                 0      1
Angle in radians. 0 is horizontal, and a        -π/2   π/2
positive angle turns the right end up
Length                                          0.3    2.5
Thickness                                       0.1    0.5
=============================================== ====== =======

The problem has no parameters, and a config cannot set another ``space``.

**What a value means.** The problem is minimized. The value is the decimal logarithm of how
many times as far the plate bends as a solid one. With 0, it is as stiff as the solid plate,
with 0.5 it bends about three times as far, and with 1 ten times.

At most 40% of the plate should be material. For more, the value gets a penalty of 0.05 per
percentage point, as much as for bending 12% further. The solid plate itself has the value 3.
A few beams have known values:

===================================================== ======== =======
Bars, each with its variables in the order above      Material Value
===================================================== ======== =======
(1, 0.5, 0, 2, 0.3), three times the same             30.0%    1.4588
(1, 0.75, -0.25, 2.1, 0.2), (1, 0.25, 0.25, 2.1,      39.9%    0.3859
0.2) and (0.3, 0.5, π/2, 1, 0.1)
===================================================== ======== =======

**How it is calculated.** The finite element method simulates the plate with 100 times 50
square elements. That takes about 0.03 seconds per candidate, always in a single thread.

**What to know about it:**

- Many random beams are bad, because no bar connects the force with the fixed edge.
- Values hold for this grid only. Two bars that miss each other by less than about 3% of the
  plate's height count as nearly joined.
- Different candidates can describe the same beam: the bars can swap places, and an angle of
  -π/2 is the same as π/2. A beam also bends as far as its mirror image.

.. _coco:

COCO's test functions
~~~~~~~~~~~~~~~~~~~~~

``bbob`` gives you the 24 functions of the suite with the same name from `COCO
<https://coco-platform.org/>`_, a platform for comparing optimizers. Many published results
exist for them. They need an extra package:

.. code-block:: bash

   uv sync --extra surrogates --extra plots --extra coco

``--extra coco`` alone removes the packages of the other two extras, if they are installed.

``function``
   The number of the function, from 1 to 24.
``dimension``
   The number of variables: 2, 3, 5, 10, 20 or 40.
``instance``
   Which copy of the function, a whole number from 1. The default is 1. See
   :ref:`coco-instances`.

========= ===============================================================================
Functions What makes them hard
========= ===============================================================================
1 to 5    Every variable can be optimized on its own. 3 and 4 have many local optima.
6 to 9    The best value of a variable depends on the others.
10 to 14  In addition, a small step in one direction changes the value far more than in
          another one.
15 to 19  Many local optima, with an overall shape that leads to the best one.
20 to 24  Many local optima without such a shape. Function 21, for example, has 101 peaks at
          random places.
========= ===============================================================================

COCO describes `every function <https://numbbo.github.io/coco/testsuites/bbob>`_ on a page of
its own.

**What a value means.** The functions are minimized. COCO's own best possible value is another
one for every function and instance, for example 40.78 for function 21, instance 1. SAMAbench
subtracts it, so a value is the distance from the best possible one, and 0 is always the best.
Published results show this distance too.

The search space is always -5 to 5 in every variable. A config cannot set another ``space``.

Tables call a function by all three numbers: ``bbob_f21_i3_d10`` is function 21, instance 3,
with 10 variables. :ref:`Filters <filters>` find it by this name, and all functions together as
``bbob``.

``examples/bbob_ga_ps_rbf.json`` is a run on function 21.


.. _coco-instances:

Instances
^^^^^^^^^

**What an instance is.** A number from which COCO calculates a copy of the function. It decides
where the best point is, what the best possible value is and, for most functions, how they are
rotated. For function 21, it also decides where the 101 peaks are, and how wide each of them
is. The same number always gives the same copy.

Every whole number from 1 gives one, so there is no complete list. The results on one instance
can be good by luck, for example if the best point is close to where the optimizer starts. With
several instances, you see whether a setup is good on the function itself.

**Which ones to use.** COCO names 15 for each year, so that results can be compared. To compare
with a published result, use the instances it was made with. These are usually those of its
year:

============ ================================
Year         Instances
============ ================================
2009         1 to 5, each three times
2010, 2011   1 to 15
2012         1 to 5, 21 to 30
2013, 2014   1 to 5, 31 to 40
2015         1 to 5, 41 to 50
2016         1 to 5, 51 to 60
2017         1 to 5, 61 to 70
2018 to 2020 1 to 5, 71 to 80
2021, 2022   1 to 5, 91 to 100
2023 to 2026 1 to 5, 101 to 110
============ ================================

**What they are called.** The numbers are the same in COCO, which only adds zeros in front:
``bbob_f21_i3_d10`` is ``bbob_f021_i03_d10`` there. This lists those of a year:

.. code-block:: python

   import cocoex

   suite = cocoex.Suite("bbob", "year:2013", "function_indices:21 dimensions:10")
   print(list(suite.ids()))  # bbob_f021_i01_d10, ..., bbob_f021_i40_d10

**How to run several.** One config names one instance. For 15 instances, write 15 configs that
differ only in ``instance`` and in the name of the experiment, and give their folder to
:ref:`samabench run <many-runs>`. In the tables, each instance is a problem of its own.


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

``genetic_algorithm``
   Keeps a population of good candidates and makes new ones from them. It starts with the
   best candidates of the initial design. In each generation, every member of the
   population is a parent once:

   - Most parents form random pairs. Each pair has two children that lie between their
     parents or a little outside.
   - Each of the others has one child, a copy in which some variables have new random
     values.

   The best of the parents and children form the next population.

   ``population_size``
      The number of candidates in the population, and in each generation. At least 2, by
      default 40. The initial design needs at least as many candidates.
   ``crossover_fraction``
      The share of the parents that form pairs, from 0 to 1. The default is 0.7.
   ``blend_gamma``
      How far the children of a pair may lie outside the range between their parents, as a
      share of that range. At least 0, by default 0.4.
   ``gene_mutation_rate``
      How likely each variable of a copy is to get a new value, from 0 to 1. The default is
      0.3.

   With few variables, many copies do not change at all: with the default rate, 49 % of
   them for 2 variables, 17 % for 5 and 3 % for 10. They are evaluated all the same, so they
   use up some of the budget.

   If a strategy tells it predicted values, they count as much as measured ones. A candidate
   whose prediction is far too good can stay in the population to the end of the run without
   ever being evaluated. This never affects the best result a run reports, which is always a
   measured one.

``differential_evolution``
   Keeps a population of good candidates and moves them by the differences between them. It
   starts with the best candidates of the initial design. In each generation, every member
   of the population is the parent of one child:

   - Three other random members form a mutant: the first one plus the difference between the
     second and the third, multiplied by ``scale_factor``.
   - The child takes some variables from the mutant and the others from its parent.
   - The child replaces its parent if it is better. It does not compete with the rest of the
     population.

   This variant is called ``rand/1/bin``. The closer the members of the population are to
   each other, the smaller the steps get.

   ``population_size``
      The number of candidates in the population, and in each generation. At least 4, by
      default 40. The initial design needs at least as many candidates.
   ``scale_factor``
      What the difference between two members is multiplied by, often called F. Above 0 and
      at most 2, by default 0.5. Higher values search more widely.
   ``crossover_rate``
      How likely each variable of a child is to come from the mutant, often called CR. From
      0 to 1, by default 0.9. One random variable always comes from the mutant. Low values
      suit problems whose variables do not depend on each other.

   If a value of a child is outside the bounds, the child gets the value halfway between its
   parent and the bound instead.

   Predicted values count as much as measured ones here too, with the same consequence as in
   ``genetic_algorithm``.


Strategies
----------

``baseline``
   Every proposed candidate gets an objective evaluation. It uses no surrogate and has no
   parameters.

``individual_based``
   The surrogate predicts the fitness of all proposed candidates, and only those with the
   best predictions are evaluated. The optimizer is told about all of them: the measured
   fitness of the evaluated ones, and the predicted fitness of the others.

   ``evaluations_per_iteration``
      The number of candidates to evaluate in each iteration. At least 1, and at most as
      many as the optimizer proposes.

   With fewer evaluations per iteration, the same budget lasts for more iterations. In
   return, the optimizer relies more on predictions, which can be wrong.

``preselection``
   The optimizer proposes several times as many candidates as usual. The surrogate predicts
   the fitness of all of them, and only those with the best predictions are evaluated. The
   optimizer is told only about the evaluated ones, so it never sees a prediction. This is
   the only strategy that also works with
   :ref:`classification surrogates <classification-surrogates>`.

   ``screening_factor``
      How many times as many candidates the optimizer proposes as usual, at least 1. With a
      factor of 3, a genetic algorithm with a population of 10 proposes 30.
   ``selection``
      ``global`` selects the best of all proposed candidates. ``per_group`` selects the best
      of each group of related candidates, so that no group can take all the places.
   ``evaluations_per_iteration``
      The number of candidates to evaluate in each iteration, at least 1 and at most as many
      as are proposed. ``global`` needs it. For ``per_group``, the optimizer decides it, so
      it must be left out.

   In ``genetic_algorithm``, a group is the children of the same parents. ``per_group``
   evaluates two children of every pair of parents and one of every other parent, which
   makes ``population_size`` evaluations in each iteration. With a factor of 1 that is every
   candidate, as with ``baseline``. In ``differential_evolution``, a group is the children of
   one parent. ``per_group`` evaluates one of them for each parent, which also makes
   ``population_size`` evaluations. With ``global``, a parent stays as it is if none of its
   children is evaluated. ``random_search`` has no groups, so it works only with ``global``.

``generation_based``
   The optimizer works with predictions for some generations, and then all candidates of one
   generation are evaluated. This repeats until the budget is used up.

   ``controlled_every``
      One in this many generations is evaluated, at least 1. With 3, two generations receive
      only predictions before each evaluated one. With 1, every generation is evaluated, as
      with ``baseline``.

   The generations from one evaluation to the next form one iteration, which
   :ref:`prediction-generations` describes. They cost no evaluations, but the optimizer can
   move far away from the measured candidates in the meantime, where predictions are often
   wrong.


Surrogates
----------

A surrogate is a model that predicts how good a candidate is. It learns from the
measurements. :doc:`surrogates` explains how a run uses it, and :doc:`configuration` shows a
config with one.

``rbf``
   Draws a smooth function through all measured values: a linear function plus one term for
   each measurement, which grows with the cube of the distance to it. RBF stands for radial
   basis function. The calculations are done by SciPy's ``RBFInterpolator``.

   ``smoothing``
      How far the function may stay away from the measured values, at least 0. With 0, the
      default, it passes through all of them. The higher the number, the closer it gets to
      a linear function.

   It needs at least one measurement more than the problem has variables, and they must not
   all lie on one line or plane. If they do, the fit is :ref:`skipped <skipped-fits>`. Of
   several equal candidates, only the first is used.

   Fits get much slower with more measurements. The ``max_size`` of
   :ref:`archive management <archive-management>` limits their number. Far away from all
   measurements, the predictions can be very large.

``tabpfn``
   Predicts with TabPFN 3.5, a neural network that was trained on many other tables. It
   learns in context: it is not trained any further, but reads the measurements again for
   every prediction. The prediction is the mean of the values it thinks are possible.

   ``model``
      Which of the two models of TabPFN 3.5 to use: ``fast``, which is the default, or
      ``normal``, which is larger, slower and needs more memory.
   ``device``
      What the calculations run on. Only ``cpu`` is possible for now, which is the default.

   It needs at least 2 measurements and takes at most 5000. It needs extra packages and a
   file with the weights of the network. Each of the two models has its own file. The README
   explains how to get them, and what the licence of the weights allows.

   On a CPU, predictions are slow, and every generation of a run needs one. As an example,
   these times were measured for 100 candidates with 2 variables, on a desktop computer
   with 12 threads:

   ============ =========== ===========
   Measurements ``fast``    ``normal``
   ============ =========== ===========
   50           1.3 seconds 3.5 seconds
   200          1.5 seconds 8 seconds
   500          3 seconds   18 seconds
   1000         6 seconds   38 seconds
   ============ =========== ===========

   With 5000 measurements, even 10 candidates took 47 seconds with ``fast`` and more than 4
   minutes with ``normal``. The ``max_size`` of :ref:`archive management
   <archive-management>` keeps the number low.

   The memory limits how many runs fit on one computer at the same time. ``fast`` needs
   about 2 GB, and almost 3 GB with 5000 measurements. ``normal`` needs about 3.5 GB.

   SAMAbench uses one exact version of the weights of each model. A different file is
   refused, so two runs with the same setting never use different models by accident. The
   file ``provenance.json`` names the model that a run used.

``tabicl``
   Predicts with TabICL 2, another neural network that was trained on many other tables.
   Like ``tabpfn``, it learns in context, and its prediction is the mean of the values it
   thinks are possible.

   ``device``
      What the calculations run on. Only ``cpu`` is possible for now, which is the default.

   It needs at least 2 measurements and takes at most 48,000. It was trained on tables with
   300 to 48,000 rows, and `its authors <https://github.com/soda-inria/tabicl>`_ have not
   tested it with smaller ones. In most runs, the first fits have fewer measurements than
   that.

   It needs the same extra packages as ``tabpfn`` and a file with the weights of the
   network, but no account. The README explains how to get them. As with ``tabpfn``, a file
   with other weights is refused.

   The model needs about 1 GB of memory.

``kriging``
   Draws a smooth function through all measured values, as ``rbf`` does, but also learns how
   far a measurement reaches. For every variable, each fit searches for a length. If it is
   short, only measurements nearby say something about a candidate. If it is very long, the
   variable hardly matters. Kriging is also called a Gaussian process. The calculations are
   done by scikit-learn's ``GaussianProcessRegressor``.

   ``kernel``
      The shape of the function. With ``matern_1_2``, it has a sharp bend at every
      measurement. ``matern_3_2``, ``matern_5_2`` and ``squared_exponential`` are smoother,
      in this order. The default is ``matern_5_2``.
   ``minimum_length``, ``maximum_length``
      The shortest and the longest length that a fit can choose, by default 0.3 and 100. The
      first one is above 0 and below the second.
   ``smoothing``
      How far the function may stay away from the measured values, as a share of their
      variance. The default is 1e-10, which is also the lowest value: the function then
      passes through all of them.
   ``restarts``
      How many more times each fit searches for the lengths, each time starting from random ones.
      The best lengths of all searches are used. The default is 0. With more, fits take longer.

   **Set** ``normalization.features`` **to** ``unit_cube``. The default lengths are meant for
   variables from 0 to 1. With other ranges, ``kriging`` can become useless.

   **The shortest length matters most.** With few measurements, most lengths end exactly at
   it. The default was chosen by trying several on ``sphere``, ``ackley``, ``rastrigin`` and
   ``rosenbrock``. With a much lower one, ``kriging`` was worse than no surrogate on most of them.
   Keep in mind that this can favour it on these functions, because no other surrogate was adjusted
   to them.

   It needs at least 2 measurements and no extra packages. Fits get much slower with more
   measurements. The ``max_size`` of :ref:`archive management <archive-management>` limits their
   number. If the search for the lengths fails, scikit-learn warns, and the best ones it has found
   are used. A few such warnings in a run are no problem.

``random_forest``
   Asks many decision trees and takes the mean of their answers. Each tree splits the search
   space into boxes and predicts the mean of the measured values in a box. The trees differ
   because each one learns from a random selection of the measurements. The calculations are
   done by scikit-learn's ``RandomForestRegressor``. The parameters have its names and
   defaults:

   ``n_estimators``
      The number of trees, at least 1. The default is 100.
   ``bootstrap``
      Whether each tree learns from a random selection of the measurements. The default is
      ``true``. With ``false``, each one learns from all of them, and the trees hardly differ unless
      ``max_features`` is below 1.
   ``max_samples``
      The size of that selection as a share of the measurements, above 0 and at most 1. The
      default, ``null``, means as many as there are measurements. One measurement can be selected
      several times.
   ``max_features``
      The share of the variables from which a tree can choose at each split, above 0 and at
      most 1. ``sqrt`` and ``log2`` calculate their number. The default is 1, which means all
      of them.
   ``criterion``
      What each split makes as small as possible: ``squared_error``, the default, or
      ``absolute_error``, which gives single extreme values less weight and is slower.

   The others make the trees smaller, so that single measurements have less influence. With the
   defaults, there is no limit, and a tree grows until every box has only one value:

   ``max_depth``
      The most splits from the top of a tree down to a box, at least 1, or ``null``.
   ``max_leaf_nodes``
      The most boxes of a tree, at least 2, or ``null``.
   ``min_samples_split``
      The fewest measurements in a box that is split again. The default is 2, the lowest value.
   ``min_samples_leaf``
      The fewest measurements in a box. The default is 1, the lowest value.
   ``min_weight_fraction_leaf``
      The same as a share of all measurements, from 0, the default, to 0.5.
   ``min_impurity_decrease``
      How much a split has to improve the tree, at least 0, which is the default.
   ``ccp_alpha``
      How strongly a finished tree is simplified, at least 0. With 0, the default, it stays as it
      is.

   A prediction is a mean of measured values, so it is never better than the best
   measurement. That is no problem for choosing candidates, because only their order counts.

   **It can be worse than no surrogate.** In a test on the same four functions as for
   ``kriging``, this happened when it learned from all measurements, but not with only the best
   30.

   It needs at least 2 measurements and no extra packages. Its fits stay fast with many
   measurements.

The other three are :ref:`classification surrogates <classification-surrogates>`. They
learn which measurements are good, and give candidates scores instead of predicting their
fitness. They work only with the strategy ``preselection``, and the setting ``targets`` has
to be ``identity``. All three have this parameter, which has no default:

``good_share``
   The share of the measurements that count as good in a fit, greater than 0 and less than
   1. With 0.3, the best 30% are good.

``svc``
   Draws a boundary between the good and the bad measurements with a support vector machine,
   the ``SVC`` of scikit-learn. The score is a measure of the distance from this boundary,
   positive on the good side and negative on the bad one. The other parameters have the
   names and defaults of scikit-learn:

   ``C``
      How much a measurement on the wrong side of the boundary counts, above 0. The default
      is 1. The higher the number, the closer the boundary follows the measurements.
   ``gamma``
      How quickly the influence of a measurement falls with the distance: a number above 0,
      or ``scale`` or ``auto``, which calculate one. The default is ``scale``. The kernel
      ``linear`` does not use it.
   ``class_weight``
      With ``balanced``, the good and the bad measurements count equally much, however many
      there are of each. With ``null``, the default, every measurement counts the same.
   ``kernel``
      The shape of the boundary: ``rbf``, which is the default, ``linear``, ``poly`` or
      ``sigmoid``.

   **Other values of** ``kernel`` **and** ``gamma`` **can make it much worse.** In a small
   test on four functions with 10 variables, it had to find the 10 best of 90 candidates.
   With the defaults, it found about 4 of them. With another kernel, or with ``gamma`` set
   to ``auto``, it found fewer than 2, and picking at random finds about 1.

   It needs at least 2 measurements and no extra packages. With the defaults, a fit to 500
   measurements takes a small fraction of a second. Some settings need far more steps, such
   as the kernel ``linear`` with a large ``C``. After 1,000,000 steps, a fit is stopped.
   scikit-learn then warns, and the unfinished model is used.

``tabicl_classifier``
   The classifier of TabICL 2. The score is the probability that a candidate is good. It has
   the parameter ``device``, the limits and the memory use of ``tabicl``, but a file with
   weights of its own. The README explains how to get it.

``tabpfn_classifier``
   TabPFN 3.5 as a classifier. The score is the probability that a candidate is good. It has
   the parameters ``model`` and ``device`` of ``tabpfn``, uses the same files with weights,
   and has the same limits. It also needs about as much time and memory.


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
