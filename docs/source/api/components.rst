Interfaces of the components
============================

Each kind of component has an interface: the methods and properties that a run uses. You need
them only to add a component of your own, and :doc:`../extending` explains how.


Problem
-------

.. autoclass:: samabench.core.problem.Problem

.. autoclass:: samabench.core.component_config.ComponentConfig

.. autoclass:: samabench.core.constants.ObjectiveDirection


Search space
------------

.. autoclass:: samabench.core.search_space.SearchSpace


Initial design
--------------

.. autoclass:: samabench.core.initial_design.InitialDesign


Optimizer
---------

.. autoclass:: samabench.core.optimizer.Optimizer

.. autoclass:: samabench.core.optimizer.OptimizerBase


Strategy
--------

.. autoclass:: samabench.core.strategy.ModelManagementStrategy

.. autoclass:: samabench.core.strategy.OptimizerDeclarations

.. autoclass:: samabench.core.strategy.RunState

.. autoclass:: samabench.core.strategy.GenerationView

.. autoclass:: samabench.core.strategy.Selection

.. autoclass:: samabench.core.constants.TellRule


Surrogate
---------

.. autoclass:: samabench.core.surrogate.BaseSurrogate

.. autoclass:: samabench.core.surrogate.SurrogateModel

.. autoclass:: samabench.core.surrogate.ClassificationSurrogateModel

.. autoclass:: samabench.core.surrogate.InContextSurrogateModel

.. autoclass:: samabench.core.surrogate.SurrogateMetadata

.. autofunction:: samabench.core.surrogate.estimator_settings


Training strategy
-----------------

.. autoclass:: samabench.core.training.TrainingStrategy

.. autoclass:: samabench.core.training.TrainingState

.. autoclass:: samabench.core.training.UpdateDecision

.. autoclass:: samabench.core.constants.SurrogateUpdateReason


Archive management
------------------

.. autoclass:: samabench.core.archive_management.ArchiveManagement

.. autoclass:: samabench.core.archive_management.TrainingData

.. autoclass:: samabench.core.archive_view.ArchiveView


Registering a component
-----------------------

.. automethod:: samabench.registry.core.Registry.register
