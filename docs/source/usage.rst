Running experiments
===================

An experiment is described by a :doc:`config <configuration>`. It can be run from the
command line or from Python. Both ways write the same :doc:`files <output>`.


From the command line
---------------------

.. code-block:: bash

   uv run samabench examples/sphere_random_search.json

When the run is complete, the command prints a summary:

.. code-block:: json

   {
     "output_dir": "output",
     "seed": 12345,
     "completed_iterations": 9,
     "objective_evaluations": 100,
     "evaluation_budget": 100,
     "best_evaluation_id": 58,
     "best_objective": 0.4636898536057892,
     "best_candidate": [
       -0.5530181036508139,
       0.3973170404604449
     ],
     "surrogate_fits": null
   }

If the run fails, the command prints the kind of the error and a message instead, and
exits with code 2:

.. code-block:: text

   UNKNOWN_OPTIMIZER: unknown component 'cma'; available=('differential_evolution', 'genetic_algorithm', 'random_search')


From Python
-----------

``run_experiment`` takes the path of a config file and returns the same summary:

.. code-block:: python

   from samabench import run_experiment

   summary = run_experiment("examples/sphere_random_search.json")
   print(summary.best_objective, summary.best_candidate)

It also takes the content of a config as a dictionary. This helps to run many similar
experiments, such as one per seed:

.. code-block:: python

   import json
   from pathlib import Path

   from samabench import run_experiment

   config = json.loads(Path("examples/sphere_random_search.json").read_text())
   for seed in range(1, 6):
       config["experiment"]["seed"] = seed
       config["experiment"]["output_dir"] = f"output/seed-{seed}"
       summary = run_experiment(config)
       print(seed, summary.best_objective)

A dictionary is checked by the same rules as a file. It may hold only values that JSON has
a form for, so ``output_dir`` has to be text and not a ``Path``.

These runs happen one after another, and each of them evaluates one candidate at a time.
To use more cores, start several commands at once, each with one thread:

.. code-block:: bash

   export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   uv run samabench seed-1.json &
   uv run samabench seed-2.json &
   wait


When a run fails
----------------

``run_experiment`` returns a summary only if the run is complete. Otherwise it raises a
``SAMAbenchError``, whose ``code`` names the kind of the error:

.. code-block:: python

   from samabench.errors import SAMAbenchError

   try:
       summary = run_experiment(config)
   except SAMAbenchError as error:
       print(error.code, error)

If the config is refused, no file is written. If the run fails later, the output folder
keeps all finished evaluations, and ``failed.json`` says what happened.


Reference
---------

.. autofunction:: samabench.run_experiment

.. autoclass:: samabench.RunSummary
   :no-members:

.. autoexception:: samabench.errors.SAMAbenchError
   :no-members:
