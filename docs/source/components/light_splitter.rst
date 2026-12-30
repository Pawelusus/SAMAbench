.. _light-splitter:

A splitter for light
====================

``light_splitter`` is an engineering problem from optics. On some chips, light runs through strips
of silicon, much like current runs through wires. A splitter divides one strip into two. Which
shape between them loses the least light?

This is a published splitter, seen from above. Silicon is ``#``, and the glass around it is ``.``:

.. code-block:: text

   ......................................................................
   ...............................#################......................
   .............................#########################################
   ...........................###########################################
   ........................##############################################
   .................#####################################################
   ######################################################################
   ######################################################................
   ######################################################................
   ######################################################################
   .................#####################################################
   ........................##############################################
   ...........................###########################################
   .............................#########################################
   ...............................#################......................
   ......................................................................
   <-- strip -->|<----------- splitter, 2 µm ---------->|<-- strips --->

- **A strip guides light,** because light is slower in silicon than in glass. It stays in the slower
  material, as in a glass fibre. All strips here are 0.5 µm wide.
- **Light gets lost** where the shape changes in a bad way. It then escapes into the glass or runs
  back.

Such a part is also called a Y-junction or Y-branch. The problem has three parameters:

``widths``
   At how many places the splitter gets a width, a whole number from 2. The default is 13.
``length``
   How long the splitter is, in micrometres. The default is 2.
``gap``
   How far the two strips behind the splitter are apart, in micrometres, from 0.1 to 0.6. The default
   is 0.2.

`Other splitters`_ explains what they change. A config cannot set another ``space``.

.. note::

   The three wavelengths of the light are fixed for now. A future version will make them a parameter,
   and this may be a breaking change: the same config with the same seed can then give other results,
   and runs from before and after it may not be comparable. ``provenance.json`` names the commit of
   SAMAbench that each run used, see :doc:`../reproducibility`.

The problem needs an extra package:

.. code-block:: bash

   uv sync --extra surrogates --extra plots --extra coco --extra splitter

uv removes the packages of every extra that you leave out. ``examples/splitter_ga_ps_rbf.json`` is a
small run.


The variables
-------------

The variables are the widths of the splitter at some places, evenly spaced from its start to its end.
Each one can be between 0.4 and 1.6 µm. By default, there are 13. The third column shows the
published splitter from the picture:

======== ===================== =========
Variable Behind the start (µm) Published
======== ===================== =========
1        0                     0.5
2        0.17                  0.5
3        0.33                  0.6
4        0.5                   0.7
5        0.67                  0.9
6        0.83                  1.26
7        1                     1.4
8        1.17                  1.4
9        1.33                  1.4
10       1.5                   1.4
11       1.67                  1.31
12       1.83                  1.2
13       2                     1.2
======== ===================== =========

The edge is a smooth curve through these widths, a cubic spline, and the lower half is the mirror
image of the upper one. Between two widths, the curve can swing a little above or below them. It
never gets thinner than 0.1 µm.

What makes the problem hard is that light is a wave. Waves from different places of the splitter add
up or cancel out, so the best value of one width depends on all others.


What a value means
------------------

The problem is **minimized**. The value is the lost light in decibels, averaged over three
wavelengths:

.. math:: f = \frac{1}{3} \sum_{\lambda} -10 \log_{10} T(\lambda)

:math:`T(\lambda)` is the share of the light with the wavelength :math:`\lambda` that arrives in the
two strips together, from 0 to 1. The wavelengths are 1.50, 1.55 and 1.60 µm. This is infrared
light, which the eye cannot see. A splitter that works for only one of them gets a bad value.

===== =====================
Value Light that arrives
===== =====================
0     All of it
0.18  96%
1     79%
3     Half
10    A tenth
===== =====================

A few splitters have known values with the default settings. This table shows the loss at each
wavelength, too:

=============================== ====== ====== ====== ======
Splitter                        1.50   1.55   1.60   Value
=============================== ====== ====== ====== ======
Published                       0.259  0.169  0.117  0.182
All widths 1.6                  0.730  0.605  0.471  0.602
A straight cone from 0.5 to 1.2 1.558  1.515  1.443  1.505
All widths 0.5                  4.821  4.450  4.130  4.467
=============================== ====== ====== ====== ======

The light cannot be measured perfectly. Even a single strip that simply goes on has a value of 0.003
instead of 0.


Other splitters
---------------

This splitter is longer and has fewer variables, and its two strips are further apart:

.. code-block:: json

   "problem": {
     "name": "light_splitter",
     "parameters": {"widths": 8, "length": 3, "gap": 0.3}
   }

- **More widths allow finer shapes,** but every width is a variable, which makes the search harder.
  With 2, the splitter is a straight cone. The simulation uses squares of 0.05 µm, so widths that are
  closer together make no sense. A splitter of 2 µm should have at most 41.
- **The length decides which shapes are good,** because the waves add up at other places. A shape that
  is good for one length can be bad for another.
- **A longer splitter takes longer to simulate.** The area is larger, and the light needs more time.
- **A larger gap is harder,** because the light has to move further apart in the same length. With more
  than 0.6 µm, even the widest splitter would not reach the outer edges of the two strips. With less
  than 0.1 µm, half of the gap would be smaller than a square of the simulation.
- **Every setting is another problem.** Values of runs with different settings cannot be compared, and
  ``samabench compare`` treats them as different problems.


How it is calculated
--------------------

`BeamZ <https://github.com/beamzorg/beamz>`_, a free program for simulating light, does the
calculation:

#. The chip is flat, so it is simulated in two dimensions, as seen from above. The thickness of the
   silicon, 220 nm, is hidden in one number, the index. It says how much slower light is than in
   empty space: 2.848 times in such a silicon layer and 1.444 times in the glass.
#. The area is divided into squares of 50 nm. Only the upper half is simulated. A metal wall in the
   middle sends the light back just as the lower half would. The other three sides swallow light, as
   if the glass went on forever.
#. A short pulse with all three wavelengths starts in the single strip. It has the form in which
   such a strip guides light. BeamZ follows the electric and the magnetic field in tiny steps of
   time, for 400 femtoseconds. A femtosecond is a millionth of a billionth of a second. After that,
   the light has passed. A splitter that is longer than 2 µm gets 200 femtoseconds for each
   micrometre.
#. Behind the splitter, the field is compared with the form in which the two strips guide light.
   Only this share counts. Light beside the strips is lost.

This kind of simulation is called the finite-difference time-domain method, or FDTD.

**The first splitter of a run takes longer than the others,** because BeamZ prepares its program
then. :doc:`Comparisons <../comparing>` count evaluations and not seconds, so this does
not influence them.


What to know about it
---------------------

- **The values are for comparing optimizers, not for building a chip.** A real part is not flat. The
  published splitter lost 0.13 dB in a simulation in three dimensions and 0.28 dB when it was built.
- **The values hold for this grid only.** With smaller squares, the loss of a splitter often changes
  by about 0.1, but the order of good and bad ones stays nearly the same.
- **Not every shape can be made.** The authors of the published splitter assumed that nothing can be
  smaller than 0.2 µm. This is not checked here.
- **The two strips stay close together.** On a real chip, they have to move apart, which loses more
  light. The authors do not say how theirs did in the simulation, so it is left out.
- **All wavelengths have the same index.** In real silicon, it differs by about 1% between them.
- **The version of BeamZ is fixed.** The program is young, and another version can give other
  values.
- **The simulation always runs on the processor,** even if there is a graphics card.


Sources
-------

**The problem** follows Y. Zhang, S. Yang, A. E.-J. Lim, G.-Q. Lo, C. Galland, T. Baehr-Jones and M.
Hochberg, `A compact and low loss Y-junction for submicron silicon waveguide
<https://doi.org/10.1364/OE.21.001310>`_, Optics Express 21(1), 1310-1316, 2013. They searched for
the best 13 widths of a splitter with these strips and this length, then built and measured it. The
strips, the default settings, the smooth curve and the published widths are theirs. The values
cannot be compared with theirs, because these things differ:

=================== ================================ =========================================
\                   ``light_splitter``               The study
=================== ================================ =========================================
Wavelengths         The mean of three                1.55 µm. Others were checked afterwards
What is measured    The loss in both strips together The power in one of them
Bounds              0.4 to 1.6 µm for every width    Not stated
Optimizer           Any of SAMAbench                 Particle swarm, 30 candidates at a time
=================== ================================ =========================================

At 1.55 µm, they state a loss below 0.2 dB for their simulation in two dimensions. Here, it is 0.17.

**The program** is Q. Wach, `BeamZ: CUDA-accelerated Differentiable FDTD for Photonics
<https://doi.org/10.5281/zenodo.25104151>`_, version 0.7.0, 2026. SiEPIC, an open toolkit for such
chips, `used an older version of it
<https://github.com/SiEPIC/gds_fdtd/blob/main/benchmarks/DEVICE_RESULTS.md>`_ for a splitter with
the same 13 widths, in three dimensions. At 1.55 µm, the loss from the single strip to one of the
two was 3.17 dB, and 3.20 dB with two commercial programs. Without any loss, it would be 3.01 dB,
because each strip gets half of the light.

**From three to two dimensions:** V. Nikkhah and others, `Inverse-designed low-index-contrast
structures on silicon photonics platform for vector-matrix multiplication
<https://arxiv.org/abs/2302.00793>`_, arXiv:2302.00793, 2023. One section explains why a flat chip
can be calculated as if it had only one index in each place. SAMAbench's index was calculated in
this way, for a silicon layer of 220 nm in glass.

**The index of silicon** comes from H. H. Li, `Refractive index of silicon and germanium and its
wavelength and temperature derivatives <https://doi.org/10.1063/1.555624>`_, Journal of Physical and
Chemical Reference Data 9, 561, 1980. It compares the measurements of many studies and recommends
3.476 for silicon at 1.55 µm.

**The index of glass** comes from D. B. Leviton and B. J. Frey, `Temperature-dependent absolute
refractive index measurements of synthetic fused silica <https://doi.org/10.1117/12.672853>`_, SPIE
Proceedings 6273, 62732K, 2006 (`free copy <https://ntrs.nasa.gov/citations/20070018851>`_). They
measured 1.444 at 1.55 µm.
