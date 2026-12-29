Repeating a run
===============

**Two runs of the same config make the same evaluations**, on the same computer with the same
software. Their ``evaluations.jsonl`` files are identical, byte by byte. This page says why, where
it ends, and how to repeat a run that someone else has made.


Where the random numbers come from
----------------------------------

All random numbers follow from ``seed`` in the config. Each role that needs some, such as the
initial design and the optimizer, gets random numbers of its own, calculated from the seed and
the name of the role.

One role can therefore not disturb another. If two configs differ only in their optimizer, both
start with the same initial design. This makes comparisons fairer: with the same seed, no
algorithm has the luck of a better start.

``provenance.json`` names the numbers of every role under ``experiment.streams``.


What a run saves about itself
-----------------------------

``resolved-config.json``
   The complete config, with every default. It is itself a config that can be run.
``provenance.json``
   The commit of SAMAbench, the version of every installed package, all settings of the surrogate,
   the processor and the number of threads. :ref:`provenance` describes every field.


How to repeat a run
-------------------

#. Get the same version of SAMAbench. Its commit is in ``provenance.json`` under
   ``experiment.source.git_commit``. If ``uncommitted_changes`` is ``true`` there, the code was
   changed after that commit, and it cannot be restored exactly:

   .. code-block:: bash

      git checkout COMMIT
      uv sync --locked

   ``--locked`` installs exactly the packages that belong to this commit. Add the extras that the
   run needs, such as ``--extra surrogates``.

#. Run the saved config into a new folder:

   .. code-block:: bash

      uv run samabench run output/study/sphere_ga/seed-3/resolved-config.json --output output/repeat

#. Compare the evaluations. The command prints nothing if they are the same:

   .. code-block:: bash

      cmp output/study/sphere_ga/seed-3/evaluations.jsonl \
          output/repeat/sphere_ga/seed-3/evaluations.jsonl


What can differ all the same
----------------------------

**Times.** ``fit_seconds``, ``evaluation_seconds`` and ``surrogate_seconds`` differ in every run.

**Other computers and other versions.** Another processor or another version of NumPy, SciPy or
scikit-learn can round the last digit of a calculation differently. An optimizer builds on its
earlier results, so a tiny difference can grow, and the two runs then go different ways.

**The neural surrogates.** They calculate with PyTorch, which `does not guarantee
<https://docs.pytorch.org/docs/stable/notes/randomness.html>`_ the same results on different
computers or with different versions. The predictions of ``tabicl`` can even differ between two
runs on the same computer, by less than one part in a million.

Such a difference matters only if two candidates have almost the same prediction. The run can
then choose the other one.

For these reasons, never judge an algorithm by one run. A good result has to hold for
:ref:`many seeds <many-runs>`, and then the last digit of a single run does not matter.
