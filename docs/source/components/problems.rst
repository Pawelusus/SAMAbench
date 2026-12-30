Problems
========

A problem calculates how good a candidate is. That value is called the objective value, and
each calculation is one evaluation of the budget.

=================== ========= ==============================================================
Name                Variables What it is
=================== ========= ==============================================================
``sphere``          1 or more A formula: a smooth bowl
``rastrigin``       1 or more A formula: a bowl covered with waves
``ackley``          1 or more A formula: a hole in a wavy plain
``rosenbrock``      2 or more A formula: a curved valley
``cantilever_beam`` 5 per bar A simulation: :doc:`how far a beam bends <cantilever_beam>`
``battery_design``  7         A simulation: :doc:`how much energy a battery cell delivers
                              <battery_design>`
``light_splitter``  2 or more A simulation: :doc:`how much light a splitter loses
                              <light_splitter>`
``bbob``            2 to 40   Formulas: :doc:`the 24 test functions of COCO <bbob>`
=================== ========= ==============================================================

By default, the beam has 3 bars and so 15 variables, and the splitter has 13.

All of these problems are minimized, except ``battery_design``, where a high value is better.

**None of them is really expensive.** Surrogates are meant for problems where one evaluation takes
minutes or hours. Here, the formulas take almost no time and the simulations only a little. The
slowest one is a battery cell that ages. The short times are intended: a comparison needs thousands
of evaluations. It therefore counts evaluations and not seconds.

.. toctree::
   :maxdepth: 1

   cantilever_beam
   battery_design
   light_splitter
   bbob


Where the calculations come from
--------------------------------

Every problem follows something published. Its page names the sources and lists what is different
here, such as the bounds. This is who does the calculation:

=================== ============================== =======================================
Problem             Calculated by                  Part of SAMAbench
=================== ============================== =======================================
Four test functions SAMAbench, with known formulas Everything
``cantilever_beam`` SAMAbench, with the method of  Everything
                    a published program
``battery_design``  `PyBaMM                        Setting the variables, choosing the
                    <https://pybamm.org/>`_        discharges, and energy per volume
``light_splitter``  `BeamZ <https://github.com/    Drawing the shape, placing the source
                    beamzorg/beamz>`_              of light and the measurement
``bbob``            `COCO                          Only the connection
                    <https://coco-platform.org/>`_
=================== ============================== =======================================

The bending of the beam was compared with `scikit-fem <https://github.com/kinnala/scikit-fem>`_, an
independent library, which gives the same results.

**The simulations are for comparing optimizers, not for designing real parts.** They leave out much
of what matters for a real beam, battery or chip, and there is no guarantee that they are correct.


Four test functions
-------------------

These are standard functions for comparing optimizers. Their best value is always 0, and it is
known where. In the formulas, :math:`d` is the number of variables, and :math:`x_i` is the
variable with the number :math:`i`. All four have one parameter:

``dimension``
   The number of variables, at least 1, or at least 2 for ``rosenbrock``. A search space in the
   config needs just as many.


``sphere``
~~~~~~~~~~

.. math:: f(x) = \sum_{i=1}^{d} x_i^2

A smooth bowl with a single optimum, where all variables are 0. It is the easiest problem.
Every variable can be improved without looking at the others, and going downhill always leads to
the best point.


``rastrigin``
~~~~~~~~~~~~~

.. math:: f(x) = \sum_{i=1}^{d} \left( x_i^2 + 10 - 10 \cos(2 \pi x_i) \right)

The bowl of ``sphere``, covered with waves of length 1. There is a local optimum near every
point whose variables are whole numbers. With 10 variables between -3 and 7, that makes about
:math:`11^{10}`, or 26 billion. The best one is where all variables are 0. An optimizer has to
leave many good points behind to find it.


``ackley``
~~~~~~~~~~

.. math::

   f(x) = 20 + e - 20 \exp\left( -0.2 \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2} \right)
          - \exp\left( \frac{1}{d} \sum_{i=1}^{d} \cos(2 \pi x_i) \right)

An almost flat area with many shallow waves, and a steep hole around the best point, where all
variables are 0. Far away from the hole, the values hardly say in which direction it is.


``rosenbrock``
~~~~~~~~~~~~~~

.. math:: f(x) = \sum_{i=1}^{d-1} \left( 100 \, (x_{i+1} - x_i^2)^2 + (1 - x_i)^2 \right)

A long, curved valley. The best point is at its bottom, where all variables are 1. The valley is
easy to find, but its bottom falls only slowly towards the best point. The best value of each
variable depends on its neighbours, so variables cannot be improved one by one.


The search space
----------------

``continuous_space`` is the only kind of search space. Every variable is a number between two
bounds, the bounds included:

``lower``, ``upper``
   Two lists with one bound per variable. Each lower bound is below its upper one.

Every problem brings its own space, so a config needs no ``space`` section. For the four test
functions, the bounds are the same in every variable:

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
:doc:`config <../configuration>`, avoid the middle too. ``cantilever_beam``, ``battery_design``,
``light_splitter`` and ``bbob`` refuse other bounds.


Sources
-------

- The formulas of ``rastrigin``, ``ackley`` and ``rosenbrock``: S. Surjanovic and D. Bingham,
  *Virtual Library of Simulation Experiments: Test Functions and Datasets*, Simon Fraser
  University: `Rastrigin <https://www.sfu.ca/~ssurjano/rastr.html>`_, `Ackley
  <https://www.sfu.ca/~ssurjano/ackley.html>`_, `Rosenbrock
  <https://www.sfu.ca/~ssurjano/rosen.html>`_. It also has `Sphere
  <https://www.sfu.ca/~ssurjano/spheref.html>`_ and plots of all four.
- What makes ``sphere``, ``rastrigin`` and ``rosenbrock`` hard, and what a result on them says:
  S. Finck, N. Hansen, R. Ros and A. Auger, `Real-Parameter Black-Box Optimization Benchmarking
  2010: Presentation of the Noiseless Functions
  <https://numbbo.github.io/gforge/downloads/download16.00/bbobdocfunctions.pdf>`_, Report
  2009/20, functions 1, 3 and 8. The functions there are moved, and the last two also changed in
  other ways. Those here are not.

The bounds were chosen for SAMAbench. Other work often uses -5.12 to 5.12 for ``sphere`` and
``rastrigin`` and -32.768 to 32.768 for ``ackley``, so its results cannot be compared directly.
Those of ``rosenbrock`` are the usual ones.
