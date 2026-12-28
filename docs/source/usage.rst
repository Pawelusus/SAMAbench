Running experiments
===================

An experiment is described by a :doc:`config <configuration>`. It can be run from the
command line or from Python. Both ways write the same :doc:`files <output>`. To run many
experiments at once, see :ref:`many-runs`.


From the command line
---------------------

.. code-block:: bash

   uv run samabench run examples/sphere_random_search.json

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

It also takes the content of a config as a dictionary. This helps to try several values of
a setting:

.. code-block:: python

   import json
   from pathlib import Path

   from samabench import run_experiment

   config = json.loads(Path("examples/sphere_random_search.json").read_text())
   for size in (10, 20, 40):
       config["initial_design"]["parameters"]["size"] = size
       config["experiment"]["output_dir"] = f"output/size-{size}"
       summary = run_experiment(config)
       print(size, summary.best_objective)

A dictionary is checked by the same rules as a file. It may hold only values that JSON has
a form for, so ``output_dir`` has to be text and not a ``Path``.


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


.. _many-runs:

Many runs with one command
--------------------------

A comparison needs many runs: every config with several seeds, because a single run can be
good or bad by chance. With ``--output``, ``samabench run`` takes many configs and starts
several runs at the same time:

.. code-block:: bash

   uv run samabench run configs/ --seeds 1-10 --at-once 4 --output output/study

If ``configs/`` holds two configs, these are 20 runs, of which 4 work at the same time. Each
one is a process of its own and gets a folder of its own, named after the
``experiment.name`` in the config:

.. code-block:: text

   output/study/sphere_ga/seed-1
   output/study/sphere_ga/seed-2
   ...
   output/study/sphere_random/seed-10

Before the first run starts, all of them are checked. If one config is wrong, nothing starts,
and the message names the file. Then a line for every run that has ended says how long it
took and about how long the rest will take:

.. code-block:: text

   20 runs, 0 finished before
   [1/20] finished output/study/sphere_ga/seed-1 in 3 s, about 14 s left

All configs run with the first seed, then all with the second one, and so on. If you stop
early, you therefore have complete results for the first seeds.


Options
~~~~~~~

``CONFIG...``
   Config files, and folders. A folder means the ``.json`` files directly in it, not those
   in its subfolders.
``--output FOLDER``
   Where the folders of all runs go. It replaces the ``output_dir`` of every config. Without
   this option, exactly one config runs as it is, and no other option is allowed.
``--seeds LIST``
   Numbers and ranges, such as ``1-10`` or ``1,3,7-9``. See below.
``--at-once N``
   How many runs work at the same time. The default is 1.
``--threads N``
   How many threads each run may use for its calculations. The default is 1.
``--only TEXT``
   Run only the configs with this text in their ``experiment.name``.
``--dry-run``
   Check everything and say how many runs would start. Nothing is started or written.

The config files themselves are never changed. ``samabench run`` ends with the exit code 0
if all runs have finished, with 2 if something was refused or a run failed, and with 130
after Ctrl+C.


Seeds
~~~~~

There are two ways to choose the seeds:

* **With** ``--seeds``, every config runs once with each of these seeds. The seed in the
  config is not used. This is the usual way to repeat experiments.
* **Without** ``--seeds``, every config runs once, with the seed written in it. Use this if
  the seed belongs to the experiment, for example if every config has another problem and
  another seed.

Two configs may have the same name if their seeds differ. If two runs would get the same
folder, nothing starts, and the message names both files.


Stopping and continuing
~~~~~~~~~~~~~~~~~~~~~~~

Ctrl+C stops all runs. To continue, type the same command again:

* **Finished runs are skipped.** More seeds or more configs can be added in the same way: only
  the new runs start.
* **All other runs start from the beginning.** A run cannot be resumed in the middle. Its old
  files are not deleted but moved to a folder beside the output folder, such as
  ``output/study-unfinished/sphere_ga/seed-3-1``. You can delete that folder.

A run that fails does not stop the others. The command lists the failed ones at the end, and
``run.log`` in each folder says what happened. The same command tries them again.

**A finished run is skipped only if its settings are still the same.** If a config has
changed, nothing starts, and the message says what is different:

.. code-block:: text

   INVALID_OUTPUT_CONFIGURATION: output/study/sphere_ga/seed-1 holds a finished run with
   other settings than configs/ga.json: experiment.evaluation_budget is 100 in the finished
   run and 200 in the config; choose another output folder

The same happens if a newer version of SAMAbench has added a setting to a component. Choose
a new output folder then, so that old and new results do not mix.


One command for each output folder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

While a command is working, its output folder is locked. A second command for the same
folder is refused. Commands for different folders can work at the same time.

The folder stays locked until the last run has ended. This matters if the command alone is
killed, for example by a system that runs out of memory: the runs it has started go on, and a
new command has to wait for them.

On Windows, there is no lock. The command prints a warning instead. Do not start a second one
for the same folder before the first one has ended.


Runs at once and threads
~~~~~~~~~~~~~~~~~~~~~~~~

One run evaluates one candidate at a time, so several runs at once are the way to use more
cores. The numerical libraries also try to use all cores in every single run. The runs then
get in each other's way: in a trial with 27 short runs on 12 logical processors, four at
once took 19 seconds with one thread each. Without a limit, only 6 of the 27 had finished
after 115 seconds.

It is therefore best to keep ``--threads 1`` and to raise ``--at-once``, up to the number of
cores. This also holds for the neural surrogates: on the same computer, ``tabicl`` made 49
predictions per minute in four runs with one thread each, and 31 in one run with six
threads. But they need much memory: up to 1.3 GB for each run with ``tabicl``, and 2.2 GB
with the fast model of ``tabpfn``. If the memory is only enough for a few runs, give each of
them more threads. Three ``tabpfn`` runs with two threads each were as fast as four with one.

Both numbers are saved in ``how-it-ran.json`` in the folder of every run, because they change
how long a run takes. They do not belong to the settings: a finished run is skipped even if
they are different now.


From Python
~~~~~~~~~~~

``run_experiments`` does the same as the command:

.. code-block:: python

   from samabench import run_experiments

   result = run_experiments(
       "configs", seeds=range(1, 11), output="output/study", at_once=4
   )
   print(result)
   for folder in result.failed:
       print((folder / "run.log").read_text())


Reference
---------

.. autofunction:: samabench.run_experiment

.. autofunction:: samabench.run_experiments

.. autoclass:: samabench.RunSummary
   :no-members:

.. autoclass:: samabench.batch.BatchResult
   :no-members:

.. autoexception:: samabench.errors.SAMAbenchError
   :no-members:
