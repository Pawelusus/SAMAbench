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
each measurement, which depends on the distance to it. RBF stands for radial basis function.
The calculations are done by SciPy's ``RBFInterpolator``, which explains the `formulas of the
kernels <https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html>`_.

``kernel``
   How the term of a measurement depends on the distance. With ``cubic``, the default, it grows
   with the cube of the distance. ``linear``, ``thin_plate_spline`` and ``quintic`` grow more
   slowly or more quickly. The term of ``gaussian``, ``inverse_multiquadric`` and
   ``inverse_quadratic`` fades away with the distance, and that of ``multiquadric`` grows almost
   evenly.
``epsilon``
   How quickly the term changes with the distance, above 0. ``gaussian``, ``multiquadric``,
   ``inverse_multiquadric`` and ``inverse_quadratic`` need it, and it has no default for them. The
   others need none: for them, it only changes what ``smoothing`` means.
``degree``
   The highest power in the function to which the terms are added: 0 for a constant, 1 for a
   linear function, 2 for one with squares. With ``null``, the default, it is the lowest one that
   suits the kernel: 1 for ``cubic`` and ``thin_plate_spline``, 2 for ``quintic`` and 0 for the
   others. A lower one is refused.
``neighbors``
   How many of the closest measurements each prediction uses. The default, ``null``, means all of
   them. The number has to be large enough for ``degree``, which means at least 11 with 10 variables
   and a linear function. If the closest ones all lie on one line or plane, the run stops with an
   error, so do not choose it too low.
``smoothing``
   How far the function may stay away from the measured values, at least 0. With 0, the
   default, it passes through all of them. The higher the number, the closer it gets to
   the function without the terms.

With a linear function, it needs at least one measurement more than the problem has variables,
and they must not all lie on one line or plane. With ``degree`` 2, it needs many more: 66 with 10
variables. If the measurements are not enough, the fit is :ref:`skipped <skipped-fits>`. Of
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
``n_estimators``
   How many times the network predicts, each time with the table arranged differently. The mean of
   all is used, and the time grows with the number. The default, ``auto``, means 8 times, or more
   for tables with very many variables.
``softmax_temperature``
   How evenly the network spreads the probabilities over the values it thinks are possible, above
   0. Higher numbers spread them more. The default, ``auto``, uses the number stored with the
   weights.
``average_before_softmax``
   Whether the mean of the predictions is taken before they become probabilities (``true``) or
   after it (``false``). The default, ``auto``, uses the choice stored with the weights.

The last three have the names that TabPFN uses. It needs at least 2 measurements and takes at
most 5000. It needs extra packages and a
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
``n_estimators``
   How many times the network predicts, each time with the table arranged differently. The mean of
   all is used, and the time grows with the number. The default is 8.
``norm_methods``
   How the variables are changed before the network sees them: a list with one or more of ``none``,
   ``power``, ``quantile``, ``quantile_rtdl`` and ``robust``. The predictions take turns with them.
   The default, ``null``, means ``none`` and ``power``.
``feat_shuffle_method``
   How the order of the variables differs between the predictions: ``latin``, which is the default,
   ``shift``, ``random`` or ``none``.
``outlier_threshold``
   How far a variable may be away from its mean, in standard deviations, above 0. Values further
   away are moved to this limit. The default is 4.

The last four have the names that TabICL uses. It needs at least 2 measurements and takes at most
48,000. It was trained on tables with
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
``degree``
   The highest power in the kernel ``poly``, at least 0. The default is 3. The other kernels do not
   use it.
``coef0``
   The constant in the kernels ``poly`` and ``sigmoid``. The default is 0. The other kernels do not
   use it.
``shrinking``
   Whether a fit may leave out measurements that seem not to matter. This is usually faster, and
   the default is ``true``.
``tol``
   How exact a fit has to be before it stops, above 0. The default is 0.001, and lower is more
   exact.
``max_iter``
   The most steps of one fit, at least 1. The default is 1,000,000. This one is not from
   scikit-learn, which has no limit.

**Other values of** ``kernel`` **and** ``gamma`` **can make it much worse.** In a small
test on four functions with 10 variables, it had to find the 10 best of 90 candidates.
With the defaults, it found about 4 of them. With another kernel, or with ``gamma`` set
to ``auto``, it found fewer than 2, and picking at random finds about 1.

It needs at least 2 measurements and no extra packages. With the defaults, a fit to 500
measurements takes a small fraction of a second. Some settings need far more steps, such
as the kernel ``linear`` with a large ``C``. After ``max_iter`` steps, a fit is stopped.
scikit-learn then warns, and the unfinished model is used.


``tabicl_classifier``
~~~~~~~~~~~~~~~~~~~~~

The classifier of TabICL 2. The score is the probability that a candidate is good. It has all
parameters, the limits and the memory use of ``tabicl``, but a file with weights of its own. The
README explains how to get it. It also has these parameters of TabICL:

``class_shuffle_method``
   How the order of "good" and "bad" differs between the predictions, with the same choices as
   ``feat_shuffle_method``. The default is ``shift``.
``softmax_temperature``
   How far the scores are moved towards 0.5, above 0. Higher numbers move them closer to it. The
   default is 0.9.
``average_logits``
   Whether the mean of the predictions is taken before they become probabilities (``true``, the
   default) or after it (``false``).


``tabpfn_classifier``
~~~~~~~~~~~~~~~~~~~~~

TabPFN 3.5 as a classifier. The score is the probability that a candidate is good. It has all
parameters of ``tabpfn``, uses the same files with weights, and has the same limits. It also needs
about as much time and memory. It has one more parameter of TabPFN:

``balance_probabilities``
   Whether the scores are corrected for the different numbers of good and bad measurements. The
   default is ``false``. The order of the candidates stays the same, so this only changes the
   scores in ``predictions.jsonl``.
