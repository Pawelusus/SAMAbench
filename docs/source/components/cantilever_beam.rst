.. _cantilever-beam:

A cantilever beam
=================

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
