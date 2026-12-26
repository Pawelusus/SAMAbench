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
   How many iterations lie between two snapshots, or ``null`` for no snapshots.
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
``sphere``, that is every variable between -5 and 5. To use other bounds, add the section:

.. code-block:: json

   "space": {
     "name": "continuous_space",
     "parameters": {"lower": [-100, -100], "upper": [100, 100]}
   }

A parameter that has a default can be left out. ``resolved-config.json`` in the output
folder holds the complete config, with the space and all defaults filled in.


When a config is refused
------------------------

A config is checked before anything is evaluated or written. Nothing is guessed or
converted: a misspelled key is an error, and so is ``"10"`` or ``true`` in place of a
number. The components also have to fit together. The run refuses, for example, an initial
design that is larger than the budget, or a space with another number of variables than
the problem.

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
