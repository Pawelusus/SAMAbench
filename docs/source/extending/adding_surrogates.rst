Adding a surrogate
==================

This page builds a small surrogate from start to end. It predicts that a candidate is as
good as the closest measured one. :doc:`../extending` explains what all components have in
common.


The file
--------

Create ``src/samabench/surrogates/nearest_measurement.py``:

.. code-block:: python

   """A surrogate that copies the value of the closest measurement."""

   import numpy as np

   from samabench.core.arrays import FloatMatrix, FloatVector
   from samabench.core.surrogate import SurrogateMetadata, SurrogateModel
   from samabench.registry.builtins import surrogates


   class NearestMeasurement(SurrogateModel):
       """Predicts the value of the closest measured candidate."""

       @property
       def metadata(self) -> SurrogateMetadata:
           """Which model it uses and how it is run."""
           return SurrogateMetadata(
               family="nearest",
               model_id="nearest_measurement",
               revision="1",
               backend="numpy",
               device="cpu",
               precision="float64",
               uses_in_context_learning=False,
           )

       def fit(self, X: FloatMatrix, y: FloatVector) -> None:
           """Remember the measurements.

           Args:
               X: The features of the candidates, one row per candidate.
               y: The value to learn for each row; lower is better.
           """
           self._rows, self._values = X, y

       def predict(self, X: FloatMatrix) -> FloatVector:
           """Predict the values of other candidates.

           Args:
               X: Their features, one row per candidate.
           """
           differences = X[:, None, :] - self._rows[None, :, :]
           distances = (differences**2).sum(axis=2)
           return self._values[np.argmin(distances, axis=1)]


   @surrogates.register("nearest_measurement", example={})
   def create_nearest_measurement() -> NearestMeasurement:
       """Build ``nearest_measurement``."""
       return NearestMeasurement()

No other file has to change.


What a run expects
------------------

- ``fit`` forgets everything from earlier fits.
- ``predict`` returns one finite number per row, in the same order.
- Lower values are better, also for a problem that is maximized.
- The rows hold features, not always the candidates themselves. A candidate can have more
  features than variables, so take the number of columns from the rows.
- The arrays are read-only. Copy one before you change it.
- All random numbers come from ``rng`` or ``seed``, which the library supplies. Otherwise a
  run cannot be repeated.
- ``metadata`` describes the exact model, for example with the version of the package it
  comes from.

A run checks the predictions and the number of measurements. If something is wrong, it ends
with an error that names the surrogate.


Optional parts
--------------

``SurrogateModel`` has a simple answer for these. Override them only if they do not fit:

============================ ============================================================
Part                         Override it if
============================ ============================================================
``minimum_training_samples`` the surrogate needs more than one measurement.
``unusable_rows``            it cannot learn from some sets of measurements. Return the
                             reason as a short text, or ``None`` if the rows are fine. The
                             fit is then :ref:`skipped <skipped-fits>`.
``prepare``                  something has to be ready before the run starts, such as a
                             file with weights.
============================ ============================================================

``src/samabench/surrogates/rbf.py`` uses the first two.

A model that stores the measurements and reads them again for every prediction inherits from
``InContextSurrogateModel`` instead. It also has a ``maximum_context_size``, the most
measurements it can store, and a ``context_size``, the number it stores now.


Testing it
----------

One test runs for every surrogate, so it finds the new one by itself:

.. code-block:: bash

   uv run pytest tests/unit/contracts/test_surrogates.py

It fits the surrogate and checks its predictions. It cannot know whether they are good, so
add a test of your own with values you can calculate by hand.
