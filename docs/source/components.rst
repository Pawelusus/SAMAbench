Components
==========

These components come with SAMAbench. A :doc:`config <configuration>` chooses one per role,
by name and with its parameters:

.. code-block:: json

   {"name": "latin_hypercube", "parameters": {"size": 20}}

====================== ==================================== ================================
Section in the config  What it decides                      Page
====================== ==================================== ================================
``problem``, ``space`` What is optimized, and between which :doc:`components/problems`
                       bounds
``initial_design``     The candidates of the first          :doc:`components/initial_designs`
                       iteration
``optimizer``          The candidates of all later          :doc:`components/optimizers`
                       iterations
``strategy``           Which of these are evaluated         :doc:`components/strategies`
``surrogate``          The model that predicts how good     :doc:`components/surrogates`
                       candidates are
``training_strategy``  When the surrogate is fitted         :doc:`components/training`
``archive_management`` Which measurements each fit uses     :doc:`components/training`
====================== ==================================== ================================

A parameter with a default can be left out. The file ``resolved-config.json`` of a run says
which values it used, see :ref:`used-parameters`.

To add a component of your own, see :doc:`extending`.

.. toctree::
   :maxdepth: 2

   components/problems
   components/initial_designs
   components/optimizers
   components/strategies
   components/surrogates
   components/training
