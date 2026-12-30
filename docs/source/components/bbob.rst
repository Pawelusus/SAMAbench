.. _coco:

COCO's test functions
=====================

``bbob`` gives you the 24 functions of the suite with the same name from `COCO
<https://coco-platform.org/>`_, a platform for comparing optimizers. Many published results
exist for them. They need an extra package:

.. code-block:: bash

   uv sync --extra surrogates --extra plots --extra coco

``--extra coco`` alone removes the packages of all other extras, if they are installed.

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
---------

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

**How to compare with a published result.** :doc:`../coco` shows it step by step.


Sources
-------

- The platform: N. Hansen, A. Auger, R. Ros, O. Mersmann, T. Tušar and D. Brockhoff, `COCO: A
  Platform for Comparing Continuous Optimizers in a Black-Box Setting
  <https://doi.org/10.1080/10556788.2020.1808977>`_, Optimization Methods and Software 36(1),
  114-144, 2021 (`preprint <https://arxiv.org/abs/1603.08785>`_).
- The formulas of all 24 functions: S. Finck, N. Hansen, R. Ros and A. Auger, `Real-Parameter
  Black-Box Optimization Benchmarking 2010: Presentation of the Noiseless Functions
  <https://numbbo.github.io/gforge/downloads/download16.00/bbobdocfunctions.pdf>`_, Report 2009/20.
