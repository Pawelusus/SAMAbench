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

       @property
       def settings(self) -> dict[str, object]:
           """Every setting of its model: it has none."""
           return {}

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
- ``settings`` names every setting of the model with its value, also those that a config
  cannot change. A run saves them in ``provenance.json``. For a model with the interface of
  scikit-learn, return ``estimator_settings(model)`` from ``samabench.core.surrogate``.

A run checks the predictions and the number of measurements. If something is wrong, it ends
with an error that names the surrogate.


Optional parts
--------------

Every surrogate has a simple answer for these. Override them only if they do not fit:

============================ ============================================================
Part                         Override it if
============================ ============================================================
``minimum_training_samples`` the surrogate needs more than one measurement, or more than
                             two if it is a classification surrogate.
``unusable_rows``            it cannot learn from some sets of measurements. Return the
                             reason as a short text, or ``None`` if the rows are fine. The
                             fit is then :ref:`skipped <skipped-fits>`.
``prepare``                  something has to be ready before the run starts, such as a
                             file with weights.
============================ ============================================================

``src/samabench/surrogates/rbf.py`` uses the first two.

A model that stores the measurements and reads them again for every prediction inherits from
two classes, for example ``class MyModel(InContextSurrogateModel, SurrogateModel)``. It also
has a ``maximum_context_size``, the most measurements it can store, and a ``context_size``,
the number it stores now.


A classification surrogate
--------------------------

:ref:`Classification surrogates <classification-surrogates>` do not predict fitness. They
learn which measurements are good and give candidates a score. They inherit from
``ClassificationSurrogateModel``, and ``score`` takes the place of ``predict``. This one
prefers candidates that are closer to a good measurement than to a bad one:

.. code-block:: python

   class NearestGood(ClassificationSurrogateModel):
       """Compares the distances to the closest good and the closest bad measurement."""

       # metadata and settings as above

       def fit(self, X: FloatMatrix, good: BoolVector) -> None:
           """Remember the measurements.

           Args:
               X: The features of the candidates, one row per candidate.
               good: Whether each candidate is good.
           """
           self._good, self._bad = X[good], X[~good]

       def score(self, X: FloatMatrix) -> FloatVector:
           """Give other candidates scores; higher is better.

           Args:
               X: Their features, one row per candidate.
           """
           return _distance(X, self._bad) - _distance(X, self._good)


   def _distance(X: FloatMatrix, others: FloatMatrix) -> FloatVector:
       """Calculate the distance from each row to the closest of the others.

       Args:
           X: The rows to start from.
           others: The rows to compare them with.
       """
       differences = X[:, None, :] - others[None, :, :]
       return np.sqrt((differences**2).sum(axis=2)).min(axis=1)


   @surrogates.register("nearest_good", example={"good_share": 0.3})
   def create_nearest_good(*, good_share: float) -> NearestGood:
       """Build ``nearest_good``.

       Args:
           good_share: The share of the measurements that count as good.
       """
       return NearestGood(good_share)

The base class checks ``good_share``, and the run decides which measurements are good. There
is always at least one of each kind. ``fit`` never sees their fitness.
``src/samabench/surrogates/svc.py`` is a complete example.


.. _surrogate-colour:

Its colour in plots
-------------------

``samabench plot`` gives a new surrogate a free colour. This can be another one in the next plot,
because it depends on which other surrogates are in it. To give yours the same colour in every plot,
add its name to ``SURROGATE_COLORS`` in ``src/samabench/analysis/style.py``:

.. code-block:: python

   SURROGATE_COLORS = {
       "tabicl": "#257de0",
       ...
       "nearest_good": "#7a5c00",
   }

Choose a colour that differs clearly from the others there. This step is optional. Optimizers,
strategies and all other components need nothing like it, because lines and markers show them.
:doc:`../plotting` explains how.


Testing it
----------

One test runs for every surrogate, so it finds the new one by itself:

.. code-block:: bash

   uv run pytest tests/unit/contracts/test_surrogates.py

It fits the surrogate and checks its predictions or scores. It cannot know whether they are
good, so add a test of your own with values you can calculate by hand.
