Surrogates
==========

A surrogate is a model that predicts how good a candidate is. It learns from the measurements.
:doc:`../surrogates` explains how a run uses it, and :doc:`../configuration` shows a config
with one.

===================== ======================================= ============== ================
Name                  Kind of model                           Predicts       Extra packages
===================== ======================================= ============== ================
``rbf``               Smooth function through the             Fitness        No
                      measurements
``kriging``           The same, and learns how far each       Fitness        No
                      measurement reaches
``random_forest``     Many decision trees                     Fitness        No
``tabicl``            Neural network                          Fitness        Yes
``tabpfn``            Neural network                          Fitness        Yes
``svc``               Support vector machine                  Good or bad    No
``tabicl_classifier`` Neural network                          Good or bad    Yes
``tabpfn_classifier`` Neural network                          Good or bad    Yes
===================== ======================================= ============== ================


``rbf``
-------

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
----------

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

On a CPU, predictions are slow, and every generation of a run needs one. This is roughly how long
one takes for 100 candidates with 2 variables:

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
----------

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
-----------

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
-----------------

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


Surrogates that only tell good from bad
---------------------------------------

These three are :ref:`classification surrogates <classification-surrogates>`. They learn which
measurements are good, and give candidates scores instead of predicting their fitness. They
work only with the strategy ``preselection``, and the setting ``targets`` has to be
``identity``. All three have this parameter, which has no default:

``good_share``
   The share of the measurements that count as good in a fit, greater than 0 and less than
   1. With 0.3, the best 30% are good.


``svc``
~~~~~~~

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
~~~~~~~~~~~~~~~~~~~~~

The classifier of TabICL 2. The score is the probability that a candidate is good. It has
the parameter ``device``, the limits and the memory use of ``tabicl``, but a file with
weights of its own. The README explains how to get it.


``tabpfn_classifier``
~~~~~~~~~~~~~~~~~~~~~

TabPFN 3.5 as a classifier. The score is the probability that a candidate is good. It has
the parameters ``model`` and ``device`` of ``tabpfn``, uses the same files with weights,
and has the same limits. It also needs about as much time and memory.
