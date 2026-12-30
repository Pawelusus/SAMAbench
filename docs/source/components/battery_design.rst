.. _battery-design:

A battery cell
==============

``battery_design`` is an engineering problem from chemistry. A battery cell consists of thin
layers. How thick and how porous should they be, so that the cell delivers as much energy as
possible for its size, both at a normal and at a high current? Which currents these are can be
chosen.

The cell is a real one: the LG M50, a round lithium-ion cell of 21 times 70 mm, bigger than an AA
battery. Inside is a long strip, rolled up. This is a cut through its layers, with their
thickness in the original cell:

.. code-block:: text

    -  +--------+--------------------+-----------+--------------------+-----------+  +
       | copper | negative electrode | separator | positive electrode | aluminium |
       | foil   |                    |           |                    | foil      |
       |        |   o  O  o O  o     |  :  :  :  |   o O  o  O  o     |           |
       |        |  O  o  O  o  O     |  :  :  :  |  O  o  O o  O      |           |
       |        |   o O  o  O  o     |  :  :  :  |   o  O  o  O o     |           |
       +--------+--------------------+-----------+--------------------+-----------+
         12 µm         85.2 µm           12 µm          75.6 µm           16 µm

- **The electrodes** consist of tiny particles that store lithium: graphite with some silicon
  oxide in the negative one, and an oxide of nickel, manganese and cobalt in the positive one.
- **The pores** between the particles are filled with a liquid, the electrolyte. The share of
  pores in a layer is its porosity.
- **The separator** is a porous film. It keeps the electrodes apart and lets lithium through.
- **The foils** carry the current out of the cell.

In a charged cell, the lithium is in the negative electrode. When the cell delivers current, the
lithium leaves these particles, moves through the liquid and enters the particles of the
positive electrode. The electrons cannot take this way. They go through the device that uses the
battery.

``cycles``
   How often the cell is used and charged again before its energy is measured, a whole number
   from 0. The default is 0, a new cell. See `Ageing`_.
``discharges``
   How this energy is measured: a list with the current in amperes and the temperature in degrees
   Celsius of each discharge. The default is ``[[5, 25], [15, 15]]``. See `Other discharges`_.

A config cannot set another ``space``. The problem needs an extra package:

.. code-block:: bash

   uv sync --extra surrogates --extra plots --extra coco --extra battery

uv removes the packages of every extra that you leave out. ``examples/battery_ga_ps_rbf.json`` is
a small run.


The variables
-------------

There are seven, in this order:

=================================== ==== ====== ======= =============
Variable                            Unit Lowest Highest Original cell
=================================== ==== ====== ======= =============
Thickness of the negative electrode µm   40     120     85.2
Thickness of the positive electrode µm   40     120     75.6
Thickness of the separator          µm   8      25      12
Porosity of the negative electrode       0.2    0.5     0.25
Porosity of the positive electrode       0.2    0.5     0.335
Radius of the negative particles    µm   1      10      5.86
Radius of the positive particles    µm   1      10      5.22
=================================== ==== ====== ======= =============

What makes the problem hard is that storing much and delivering it quickly need opposite things:

- **Thick electrodes** hold more lithium, but its way through the liquid is longer.
- **More pores** make this way easier, but leave less room for the particles. Whatever is not a
  pore is material that stores lithium, so its share is 1 minus the porosity.
- **The two electrodes have to match.** Lithium that finds no place in the other electrode is
  useless.
- **A thin separator and small particles** are better in a new cell. The model does not know
  whether such a cell could be made. If the cell ages, small particles lose more lithium.


What a value means
------------------

The problem is **maximized**. The value is the energy per volume, in watt-hours per litre:

.. math:: f = \frac{E_1 + E_2 + \dots + E_n}{n V}

The charged cell is discharged :math:`n` times, each time from the same state until its voltage has
fallen to 2.5 volts. :math:`E_1` to :math:`E_n` are the energies that it delivers. By default, there
are two discharges:

=========== ======= ===========
Discharge   Current Temperature
=========== ======= ===========
1 Normal    5 A     25 °C
2 Demanding 15 A    15 °C
=========== ======= ===========

:math:`V` is the volume of all five layers: their thickness together, times 0.065 m times 1.58 m,
the size of the unrolled strip. The foils always have 12 and 16 µm. `PyBOP
<https://github.com/pybop-team/PyBOP/blob/HEAD/pybop/pybamm/parameter_utils.py>`_, a program that
designs batteries with PyBaMM, calculates the volume in the same way.

There are two because with the first one alone, thick and dense cells would win. Four new
cells show this, with the energy of each discharge per litre. Numbers
after a name are the seven variables:

============================================ ====== ========= =====
Cell                                         Normal Demanding Value
============================================ ====== ========= =====
The original cell                            839    360       599.3
Thick and dense: 120, 120, 8, 0.2, 0.2, 5, 5 915    56        485.6
Thin and porous: 40, 40, 8, 0.5, 0.5, 5, 5   438    317       377.3
The original cell with particles of 1 µm      893    564       728.9
============================================ ====== ========= =====

The thick cell stores the most, but at the high current it is empty before most of its lithium
has moved.

**A value of exactly 0 means that a simulation failed**, because its equations could not be solved,
the discharge did not end at 2.5 volts or the cell could not finish all cycles. PyBaMM then prints
an error message, and the run goes on. One failed simulation is enough. This is rare with the
default discharges, and no working cell has the value 0.


Other discharges
----------------

``discharges`` can have one or more pairs of a current and a temperature. This looks for a cell that
only has to deliver 5 A at 25 °C:

.. code-block:: json

   "problem": {"name": "battery_design", "parameters": {"discharges": [[5, 25]]}}

- **The current decides which cells are good.** The table above shows it: the thick and dense cell is
  better than the original one at 5 A, and much worse at 15 A. The temperature changes little, see
  `What to know about it`_.
- **A current has to be at least 0.5 A.** PyBaMM ends every discharge after 24 hours. With less
  current, the cells that store the most would not be empty by then. They would count as failed, and
  the search would avoid the best cells.
- **If no cell can deliver a current,** all values are 0. SAMAbench sets no upper limit, so try
  a high current with a few evaluations first.
- **Every list is another problem.** Values of runs with different discharges cannot be compared, and
  ``samabench compare`` treats them as different problems.
- **Each discharge is a simulation of its own,** so a cell takes longer with more of them.


Ageing
------

A battery stores less and less the more often it is used. With ``cycles``, the search looks for a
cell that is still good after that:

.. code-block:: json

   "problem": {"name": "battery_design", "parameters": {"cycles": 10}}

Before the discharges that count, the cell goes through this cycle again and again, always at 25 °C:

#. Discharge at 5 A down to 2.5 volts.
#. Charge at 1.5 A up to 4.2 volts.
#. Hold 4.2 volts until the current has fallen to 0.05 A.

Each time, some lithium reacts with the liquid at the surface of the negative particles. It stays
there as a film, which is called SEI (solid electrolyte interphase). This lithium is lost, and the
film makes it harder for the rest to pass. Small particles have more surface for the same amount of
material, so they lose more. A cell that is better when it is new can therefore be worse when it is
old. The last row shows this, compared with the first. The discharges are the default ones:

============================================ ====== ========= =========
Cell                                         New    10 cycles 20 cycles
============================================ ====== ========= =========
The original cell                            599.3  491.8     436.8
Thick and dense: 120, 120, 8, 0.2, 0.2, 5, 5 485.6  388.1     352.3
Thin and porous: 40, 40, 8, 0.5, 0.5, 5, 5   377.3  283.2     220.3
The original cell with particles of 1 µm     728.9  412.4     296.6
============================================ ====== ========= =========

- **The cell ages very quickly.** The numbers of the film are examples from other studies and were
  not measured on this cell. The study that the cycle comes from simulates 1000 cycles. Here, a few
  are enough to make a difference.
- **Only the film ages the cell.** Real cells also age in other ways. For example, particles crack,
  and lithium settles as metal.
- **The film does not narrow the pores.** PyBaMM could do this, but it would then leave all of the
  salt in the pores that remain. The liquid would get stronger, and old cells would deliver more at
  the high current than newer ones.
- **Every number of cycles is another problem.** Values of runs with different numbers cannot be
  compared.


How it is calculated
--------------------

`PyBaMM <https://pybamm.org/>`_, a free program for simulating batteries, does the calculation:

#. It starts with its description of the original cell, called ``Chen2020``. The seven variables
   replace the values there.
#. If the cell has to age, it simulates all cycles. Every discharge starts from the state after the
   last one.
#. It simulates each discharge with the Doyle-Fuller-Newman model, the standard model of a
   lithium-ion cell, named after its authors. The model looks at the cell along one line, from one
   foil to the other. At every point of this line, it follows how much lithium is in the liquid,
   how much is in a particle at this place, from its centre to its surface, how quickly lithium
   passes from one to the other, and the voltage in the liquid and in the solid material.
#. The equations are solved in small steps of time, until the voltage between the foils is down
   to 2.5 volts.
#. The energy is voltage times current, added up over the whole discharge.

**The more cycles, the longer a cell takes.** This problem takes the longest of all in SAMAbench, but
it is still short for a simulation. :doc:`Comparisons <../comparing>` count evaluations and not
seconds, so this does not influence them.


What to know about it
---------------------

- **The values are for comparing optimizers, not for building a battery.** The authors of
  ``Chen2020`` compared the model with real cells at 25 °C and up to 7.5 A. The demanding
  discharge is far outside of that, and so are all others with more current.
- **The cold changes little.** In this description, only the reaction at the surface of the
  particles gets slower when it is cold. A real cell would lose more. What makes the second
  discharge demanding is the current.
- **Much is left out:** the cell does not get warm and costs nothing, and nobody checks whether it
  could be made or would be safe.
- **Both foils count in full.** In the real cell, each foil is coated on both sides, so only half of
  it belongs to one pair of electrodes. The original cell would have a value about 7% higher
  that way. Counting them in full gives the same volume as PyBOP.
- **The current is the same for every cell,** no matter how much it stores.
- **The version of PyBaMM is fixed,** because another one can give slightly other values.
- **PyBaMM can send usage data to its authors.** SAMAbench switches this off. To allow it, set the
  environment variable ``PYBAMM_DISABLE_TELEMETRY`` to ``false``.


Sources
-------

**The problem** follows D. Han, M. Lee and I. Lee, `LLM-Assisted Multi-Fidelity Bayesian
Optimization: Fusing Expert Knowledge with Numerical Data <https://arxiv.org/abs/2611.24377>`_,
arXiv:2611.24377, 2026. The study uses this battery to test an optimizer. The seven variables, both
default discharges, the cell and the model are the same. The values cannot be compared with theirs,
because these things differ, and the ageing is SAMAbench's own addition:

====================== ============================ =====================================
\                      ``battery_design``           The study
====================== ============================ =====================================
Bounds                 Wide, see `The variables`_   15 to 20% around the original cell
Volume                 With both foils              Only the electrodes and the separator
Precision of the       A relative error of 0.000001 A relative error of 0.0001 for each
solver                 for each step                step
====================== ============================ =====================================

**The original cell** was measured by C.-H. Chen, F. Brosa Planella, K. O'Regan, D. Gastol, W. D.
Widanage and E. Kendrick, `Development of Experimental Techniques for Parameterization of
Multi-scale Lithium-ion Battery Models <https://doi.org/10.1149/1945-7111/ab9050>`_, Journal of The
Electrochemical Society 167(8), 080534, 2020. They opened cells of this type and measured 35
numbers that a simulation needs, such as the thickness of the layers and the size of the particles.
Then they changed eight of them, until the simulated voltage was close to that of a real cell.
``Chen2020`` holds the changed numbers.

**The model** is explained by S. G. Marquis, V. Sulzer, R. Timms, C. P. Please and S. J. Chapman,
`An asymptotic derivation of a single particle model with electrolyte
<https://doi.org/10.1149/2.0341915jes>`_, Journal of The Electrochemical Society 166(15),
A3693-A3706, 2019 (`preprint <https://arxiv.org/abs/1905.12553>`_). The article is about a simpler
model, but its second section describes the full one, with a drawing and all equations. PyBaMM names
it as the source of its version.

**The cycle** is the standard one of S. E. J. O'Kane, W. Ai, G. Madabattula, D. Alonso Alvarez, R.
Timms, V. Sulzer, J. S. Edge, B. Wu, G. J. Offer and M. Marinescu, `Lithium-ion battery degradation:
how to model it <https://arxiv.org/abs/2112.02037>`_, arXiv:2112.02037, 2022. They simulate 1000
cycles of the same kind of cell and explain the ways in which it ages. Their film follows other
equations and grows much more slowly.

**The film** follows PyBaMM's model ``ec reaction limited``, with the numbers in ``Chen2020``.
`PyBaMM's documentation
<https://docs.pybamm.org/en/stable/source/api/parameters/parameter_sets.html>`_ says that these
numbers are examples and names the studies that they come from.

**The program** is described by V. Sulzer, S. G. Marquis, R. Timms, M. Robinson and S. J. Chapman,
`Python Battery Mathematical Modelling (PyBaMM) <https://doi.org/10.5334/jors.309>`_, Journal of
Open Research Software 9(1), 14, 2021.
