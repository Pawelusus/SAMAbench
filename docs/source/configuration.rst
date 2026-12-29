The config file
===============

One JSON file describes one experiment. This one evaluates 20 candidates of a Latin
hypercube first, and then 10 random candidates in each iteration, 100 in all:

.. literalinclude:: ../../examples/sphere_random_search.json
   :language: json

``schema_version`` is the version of this format and has to be ``2``.


The experiment
--------------

``name``
   A name for the output files.
``seed``
   A whole number from 0. All random numbers of the run follow from it, so the same config
   gives the same results.
``evaluation_budget``
   The most objective evaluations the run may make, the initial design included. The run
   ends when the next iteration would not fit, so a few evaluations can stay unused.
``snapshot_interval``
   How many iterations lie between two snapshots, or ``null`` for no snapshots. A snapshot is a
   small file that sums up the progress so far. Nothing is lost without snapshots: every
   evaluation is saved right away, ``compare`` does not read them, and a run cannot be resumed
   from one. They help to watch a long run.
``output_dir``
   The folder for the output files. Every run needs one of its own.


The components
--------------

Every other section chooses a component by its ``name`` and sets its ``parameters``.
:doc:`components` lists all of them.

=================== =====================================================================
Section             What it chooses
=================== =====================================================================
``problem``         What is optimized.
``space``           Which candidates are allowed. This section can be left out.
``initial_design``  The candidates of the first iteration.
``optimizer``       The candidates of all later iterations.
``strategy``        Which of these are evaluated.
=================== =====================================================================

Without a ``space`` section, the run uses the space that the problem supplies. For
``sphere``, that is every variable between -3 and 7. To use other bounds, add the section:

.. code-block:: json

   "space": {
     "name": "continuous_space",
     "parameters": {"lower": [-100, -100], "upper": [100, 100]}
   }

Four problems refuse this section, because their bounds are a part of them:
:ref:`cantilever_beam <cantilever-beam>`, :ref:`battery_design <battery-design>`,
:ref:`light_splitter <light-splitter>` and :ref:`bbob <coco>`.

Some strategies use a surrogate, a model that predicts how good a candidate is. They need
four more sections, which the next part describes.

A parameter that has a default can be left out. ``resolved-config.json`` in the output
folder holds the complete config, with the space and all defaults filled in.


A run with a surrogate
----------------------

This config uses the same problem, initial design and optimizer as
``sphere_ga_baseline.json``. The surrogate predicts the fitness of the 10 candidates of each
generation, and only the 5 best ones are evaluated:

.. literalinclude:: ../../examples/sphere_ga_ib_rbf.json
   :language: json

Four more examples are the same experiment with other choices. In
``sphere_ga_ps_rbf.json``, the surrogate chooses 10 of 30 candidates.
``sphere_ga_ps_kriging.json`` does the same with another surrogate. In
``sphere_ga_ps_svc.json``, a :ref:`classification surrogate <classification-surrogates>`
does this with scores instead of predicted fitness. In ``sphere_ga_gb_rbf.json``, two
generations receive only predictions, and every third one is evaluated completely.

====================== ==================================================================
Section                What it chooses
====================== ==================================================================
``surrogate``          The model that predicts.
``normalization``      What is scaled for the model.
``training_strategy``  When the model is fitted again.
``archive_management`` Which measurements each fit uses.
====================== ==================================================================

``normalization`` is not a component. It has two settings of its own, and both have to be
there:

``features``
   ``unit_cube`` scales every variable to the range from 0 to 1. ``identity`` leaves the
   candidates as they are.
``targets``
   ``standard`` scales the fitness values to a mean of 0 and a standard deviation of 1.
   ``identity`` leaves them as they are. A
   :ref:`classification surrogate <classification-surrogates>` needs ``identity``.

:doc:`surrogates` explains what a run does with all of this.

If the strategy uses a surrogate, all four sections have to be there. If it does not, as
with ``baseline``, none of them may be. Otherwise a run could look as if it had used a
surrogate when it had not.


When a config is refused
------------------------

A config is checked before anything is evaluated or written. Nothing is guessed or
converted: a misspelled key is an error, and so is ``"10"`` or ``true`` in place of a
number. The components also have to fit together. The run refuses, for example, an initial
design that is larger than the budget, a space with another number of variables than the
problem, a surrogate that needs more measurements than the initial design has, or a strategy
that selects from groups of candidates with an optimizer that has none.

The error starts with a code that names its kind:

================================ ========================================================
Code                             What is wrong
================================ ========================================================
``INVALID_CONFIGURATION``        A key is missing or unknown, or the file is not JSON.
``INVALID_SEED``                 The seed.
``INVALID_EVALUATION_BUDGET``    The evaluation budget.
``INVALID_SNAPSHOT_INTERVAL``    The snapshot interval.
``INVALID_OUTPUT_CONFIGURATION`` The output folder, for example because another run used
                                 it.
``UNKNOWN_OPTIMIZER``            No optimizer has this name. Every role has such a code.
``INVALID_COMPONENT_PARAMETERS`` A parameter of a component.
``INVALID_SEARCH_SPACE``         The bounds of the search space.
``INCOMPATIBLE_COMPONENTS``      The components do not fit together.
================================ ========================================================
