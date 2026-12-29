Quickstart
==========

This page leads from the installation to a first comparison: does a surrogate help a genetic
algorithm?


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

At the end, it prints a summary. The most important line is ``best_objective``, the lowest value
that the run has found. The best possible one is 0. The folder ``output/sphere_ga_baseline`` now
holds every evaluation, and all settings and versions that the run used. :doc:`output` describes the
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

Then compare them:

.. code-block:: bash

   uv run samabench compare output/first-study

This prints three tables. The first one sorts the setups by the median of their results, and lower
is better. The second one says whether the first setup is really better or perhaps only had luck.
The third one shows how fast the setups were. :doc:`comparing` explains every number.

``sphere`` is the easiest problem. What you see there says little about others.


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
