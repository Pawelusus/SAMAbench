.. _cantilever-beam:

A cantilever beam
=================

``cantilever_beam`` is an engineering problem. A plate is fixed to a wall at its left edge, and
a force pulls down at the middle of its right edge. The plate is almost empty. Where should a few
bars of material go, so that it bends as little as possible?

.. code-block:: text

   wall
    |+--------------------------------------+
    ||                                      |
    ||                                      |
    ||          the bars go in here         +---.   height 1
    ||                                      |   |
    ||                                      |   v  force
    |+--------------------------------------+
                    length 2

Such a part is called a cantilever: a balcony, a shelf bracket or the wing of a plane is held at
one end only. Finding the best place for material is called topology optimization, and this
plate is a common example.

The problem has two parameters:

``bars``
   How many bars there are, a whole number from 1. The default is 3.
``material_limit``
   How much of the plate should be material at most, as a share from 0 to 1. It has to be above 0,
   and with 1, there is no limit. The default is 0.4.

`Other beams`_ explains what they change. A config cannot set another ``space``.


The variables
-------------

Each bar has five variables, so by default there are 15. The first five describe the first bar, and
so on. The unit of length is the height of the plate:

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

The bars can overlap, and whatever lies outside the plate is cut off.


What a value means
------------------

The problem is minimized. The value is

.. math:: f = \log_{10} \frac{u}{u_\text{solid}} + 5 \, \max(0, \; m - m_\text{limit})

where :math:`u` is how far the point with the force moves, :math:`u_\text{solid}` how far it
moves if the whole plate is solid, :math:`m` the share of the plate that is material, from 0 to 1,
and :math:`m_\text{limit}` the parameter ``material_limit``.

- **The first part is the bending.** With 0, the beam is as stiff as the solid plate, with 0.5 it
  bends about three times as far, and with 1 ten times. The logarithm is there because the worst
  beams bend 1000 times as far, which would hide all differences between good ones.
- **The second part is a penalty.** By default, at most 40% of the plate should be material. Without
  a limit, the solid plate would be the best answer. Each percentage point above it costs 0.05, as
  much as bending 12% further, so breaking the limit does not pay. The solid plate itself has the
  value 3.

A few beams have known values, here with the default limit. This one has three equal bars, (1, 0.5,
0, 2, 0.3), and so in fact a single one in the middle. It uses 30.0% material and has the value
1.4588:

.. code-block:: text

   |..................................................
   |..................................................
   |..................................................
   |..................................................
   |##################################################
   |##################################################
   |..................................................
   |..................................................
   |..................................................
   |..................................................

This one has the bars (1, 0.75, -0.25, 2.1, 0.2), (1, 0.25, 0.25, 2.1, 0.2) and
(0.3, 0.5, π/2, 1, 0.1). It uses 39.9% material and has the value 0.3859:

.. code-block:: text

   |################..................................
   |.....####################.........................
   |......###......####################...............
   |......###................####################.....
   |......###.........................################
   |......###.........................################
   |......###................####################.....
   |......###......####################...............
   |.....####################.........................
   |################..................................

If no bar connects the force with the wall, only the nearly empty rest of the plate holds the
force. The beam then bends very far and gets a bad value.


Other beams
-----------

This beam has 10 bars, and so 50 variables, and half of the plate may be material:

.. code-block:: json

   "problem": {
     "name": "cantilever_beam",
     "parameters": {"bars": 10, "material_limit": 0.5}
   }

- **More bars make the search harder,** because every bar adds five variables. They also allow better
  beams. The simulation takes as long as before.
- **Many bars are often too heavy.** With 3 bars, most random beams keep the default limit. With 6 or
  more, nearly none does, so the search first has to make them lighter.
- **The limit decides which beams are good.** With a lower one, beams need thinner bars, and one that
  was good before can now be too heavy.
- **A limit below about 0.2 does not hold.** No beam that light is stiff. A heavier one is then better
  in spite of the penalty.
- **Every setting is another problem.** Values of runs with different settings cannot be compared, and
  ``samabench compare`` treats them as different problems.


How it is calculated
--------------------

The finite element method simulates the plate:

#. The plate is divided into 100 times 50 square elements. Each gets a share of material from 0
   to 1, depending on how much of it the bars cover.
#. The corners of the elements can move along the plate and up or down. For each of these
   movements, there is one equation: the forces of the elements around a corner have to cancel
   out. Without the corners at the wall, which cannot move, that makes 10,200 equations.
#. The equations are solved, which gives the movement of every corner. The one with the force is
   the result.

**The problem is not expensive,** because the plate is small. It stands in for simulations that are,
where one candidate can take minutes or hours. A surrogate is worth its time only there, but
thousands of runs would take very long. That is why :doc:`comparisons <../comparing>` count
evaluations and not seconds: which surrogate needs fewer evaluations does not depend on how long one
takes.

The simulation always uses a single thread. The last digits of a value would otherwise depend on
the number of threads.


What to know about it
---------------------

- Values hold for this grid only. Two bars that miss each other by less than about 3% of the
  plate's height count as nearly joined.
- Different candidates can describe the same beam: the bars can swap places, and an angle of
  -π/2 is the same as π/2. A beam also bends as far as its mirror image.
- The model is simplified. It says nothing about whether a real beam would break.


Sources
-------

**The problem** follows J. Westra, I. Olarte Rodríguez, N. van Stein, T. Bäck and E. Raponi,
`Investigating the Interplay of Parameterization and Optimizer in Gradient-Free Topology
Optimization: A Cantilever Beam Case Study <https://arxiv.org/abs/2601.22241>`_,
arXiv:2601.22241, 2026. The shape of the plate, the wall, the force and the grid of 100 times 50
elements are the same. They also describe each bar with five numbers and use differential
evolution. The values cannot be compared with theirs, because these things differ:

======================== =============================== =====================================
\                        ``cantilever_beam``             The study
======================== =============================== =====================================
Bars                     3 by default, placed freely     4, 8 or 20, half of them mirrored
A bar's five numbers     Middle, angle, length and       Both end points and thickness
                         thickness
Material                 Equally stiff in all directions Stiffer in one direction
Most material            40% by default, with a penalty  50%, with a penalty
Bars without connection  Simulated like all others       Get a penalty and are not simulated
======================== =============================== =====================================

**The idea of moving bars** comes from X. Guo, W. Zhang and W. Zhong, `Doing Topology Optimization
Explicitly and Geometrically: A New Moving Morphable Components Based Framework
<https://doi.org/10.1115/1.4027609>`_, Journal of Applied Mechanics 81(8), 2014 (`preprint
<https://arxiv.org/abs/1404.4820>`_). Usually, topology optimization decides for every small element
of the plate how much material it gets. Here, that would be 5000 variables, far too many for the
optimizers and surrogates of SAMAbench. This article describes a shape by a few bars instead, each
with a position, an angle, a length and a thickness. Its first example is a plate with the same
wall and the same force. ``cantilever_beam`` does the same with three bars by default, and so it has
only 15 variables.

**The simulation** follows E. Andreassen, A. Clausen, M. Schevenels, B. S. Lazarov and O. Sigmund,
`Efficient topology optimization in MATLAB using 88 lines of code
<https://doi.org/10.1007/s00158-010-0594-7>`_, Structural and Multidisciplinary Optimization
43(1), 1-16, 2011. This article is not about this beam but about the method: it explains a short
program, step by step, that calculates how far a plate bends and then improves its shape. Its
example is another common beam, which rests on a support at each end. ``cantilever_beam`` uses only
the first part, the bending, in code of its own. A solid element resists the forces exactly as in their program. An
empty one still has a very small stiffness there too, because the equations would otherwise have no
solution. It is 0.001 of the solid one here and 0.000000001 there.
