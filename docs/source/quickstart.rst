Quickstart
==========

This page leads from the installation to a first comparison: does a surrogate help a genetic
algorithm? It takes a few minutes.


Install
-------

SAMAbench needs Python 3.11 or newer and `uv <https://docs.astral.sh/uv/>`_:

.. code-block:: bash

   git clone https://github.com/Pawelusus/SAMAbench.git
   cd SAMAbench
   uv sync

The neural surrogates and COCO's test functions need extra packages, which the README describes.
This page does not use them.


Run one experiment
------------------

The folder ``examples/`` has finished configs. This one looks for the lowest point of ``sphere``,
a smooth bowl with 2 variables, with a genetic algorithm and 100 evaluations:

.. code-block:: bash

   uv run samabench run examples/sphere_ga_baseline.json

At the end, it prints a summary. The most important lines are:

.. code-block:: text

   "output_dir": "output/sphere_ga_baseline",
   "objective_evaluations": 100,
   "best_objective": 0.04927581930046118,

The best possible value is 0, so 0.049 is close. The folder ``output/sphere_ga_baseline`` now holds
every evaluation, and all settings and versions that the run used. :doc:`output` describes the
files.

A second run of the same command is refused, because every run needs a folder of its own. Delete
the folder first, or change ``output_dir`` in the config.


Compare two algorithms
----------------------

``examples/sphere_ga_ps_rbf.json`` is the same experiment with a surrogate. The genetic algorithm
proposes three times as many candidates, and the surrogate chooses which of them are evaluated.
The number of evaluations stays the same.

A single run can be good by chance. So run both configs with ten seeds each, four runs at a time:

.. code-block:: bash

   uv run samabench run examples/sphere_ga_baseline.json examples/sphere_ga_ps_rbf.json \
       --seeds 1-10 --at-once 4 --output output/first-study

This takes less than a minute. Then compare them:

.. code-block:: bash

   uv run samabench compare output/first-study

This is the first of the three tables that it prints, with some columns left out here:

.. code-block:: text

   Place    surrogate    strategy        Runs      Median    Middle half of the runs
   ---------------------------------------------------------------------------------
       1    rbf          preselection      10    0.000126       1.49e-05 to 0.000579
       2    none         baseline          10      0.0165          0.00513 to 0.0422

Lower is better. The surrogate helps a lot here: with it, the median result is about 130 times
closer to the best possible value. ``sphere`` is an easy function to learn, though. On others,
the difference can be smaller, or a surrogate can even do harm.


Change something
----------------

Copy one of the configs, give it another ``name`` and change a part. For example, replace
``surrogate`` by another one:

.. code-block:: json

   "surrogate": {"name": "random_forest", "parameters": {"n_estimators": 200}}

Run it into the same folder, and ``compare`` shows all three.


Where to go next
----------------

=========================================================== ================================
What you want to do                                         Page
=========================================================== ================================
Understand every section of a config                        :doc:`configuration`
See all problems, optimizers and surrogates with their      :doc:`components`
parameters
Run a large experiment overnight                            :ref:`many-runs`
Understand the tables of ``compare``                        :doc:`comparing`
Draw the results                                            :doc:`plotting`
Repeat a run exactly                                        :doc:`reproducibility`
Add an optimizer or a surrogate of your own                 :doc:`extending`
=========================================================== ================================
