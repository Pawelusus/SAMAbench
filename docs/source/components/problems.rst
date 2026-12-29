Problems
========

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
:doc:`config <../configuration>`, avoid the middle too.

.. toctree::
   :maxdepth: 1

   cantilever_beam
   bbob


Search spaces
-------------

``continuous_space``
   Every variable is a number between two bounds, the bounds included.

   ``lower``, ``upper``
      Two lists with one bound per variable. Each lower bound is below its upper one.
