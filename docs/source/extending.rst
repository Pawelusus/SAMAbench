Adding a component
==================

A component is a part of an experiment that a config chooses by name, such as an
optimizer or a problem. To add one, create one file in the package of its role. No other
file has to change: SAMAbench finds the new component by itself.

===================== ==================================== =======================
Role                  Package                              Registry
===================== ==================================== =======================
Search space          ``samabench.spaces``                 ``spaces``
Problem               ``samabench.problems``               ``problems``
Initial design        ``samabench.initial_designs``        ``initial_designs``
Optimizer             ``samabench.optimizers``             ``optimizers``
Strategy              ``samabench.strategies``             ``strategies``
Surrogate             ``samabench.surrogates``             ``surrogates``
Training strategy     ``samabench.training_strategies``    ``training_strategies``
Archive management    ``samabench.archive_management``     ``archive_managements``
===================== ==================================== =======================


Registering it
--------------

The file holds the component's class and a function that builds it. The decorator above
that function registers it, under the same name as the file:

.. code-block:: python

   # src/samabench/optimizers/my_optimizer.py
   from samabench.registry.builtins import optimizers


   @optimizers.register("my_optimizer", example={"batch_size": 4})
   def create_my_optimizer(*, space, rng, batch_size: int, step: float = 0.1):
       return MyOptimizer(space, rng, batch_size, step)

A config can now choose it:

.. code-block:: json

   {"name": "my_optimizer", "parameters": {"batch_size": 20}}

``example`` holds parameters that a test can build the component with.


What the class has to offer
---------------------------

Each role has an interface in ``samabench.core``: a list of the methods and properties that
a run uses, with a description of each. The class needs all of them, but it does not have to
inherit from the interface.

===================== =================================================================
Role                  Interface
===================== =================================================================
Search space          ``SearchSpace`` in ``samabench.core.search_space``
Problem               ``Problem`` in ``samabench.core.problem``
Initial design        ``InitialDesign`` in ``samabench.core.initial_design``
Optimizer             ``Optimizer`` in ``samabench.core.optimizer``
Strategy              ``ModelManagementStrategy`` in ``samabench.core.strategy``
Surrogate             ``SurrogateModel`` or ``ClassificationSurrogateModel`` in
                      ``samabench.core.surrogate``
Training strategy     ``TrainingStrategy`` in ``samabench.core.training``
Archive management    ``ArchiveManagement`` in ``samabench.core.archive_management``
===================== =================================================================

An optimizer can inherit from ``OptimizerBase``, which already has the parts that most
optimizers do not need. The page :doc:`extending/adding_optimizers` has a complete example.

A problem calculates the values of candidates and names its search space. The page
:doc:`extending/adding_problems` has a complete example.

A strategy says how many evaluations each iteration needs, and selects the candidates. The
page :doc:`extending/adding_strategies` has a complete example.

A surrogate has to inherit from ``SurrogateModel``. It needs ``metadata``, ``settings``,
``fit`` and ``predict``. One that only tells good candidates from bad ones inherits from
``ClassificationSurrogateModel`` instead and has ``score`` in place of ``predict``. If a
surrogate cannot learn from every set of measurements, it also needs ``unusable_rows``,
which says why. A model that stores the measurements and reads them again for every
prediction, such as TabPFN, also inherits from ``InContextSurrogateModel`` and says how many
measurements it can store. The page :doc:`extending/adding_surrogates` has a complete
example.

Candidates are passed around as a NumPy matrix with one candidate per row. Such a matrix is
read-only, so copy it before you change it.


Parameters
----------

The keywords of the function are the component's parameters. Their types decide which
values a config may contain, and nothing is converted silently:

======================= ==============================================================
Type in the function    Accepted in a config
======================= ==============================================================
``int``                 ``3``, but not ``3.0``, ``"3"`` or ``true``
``float``               ``0.5`` and ``3``, but not ``"0.5"``, ``true`` or ``NaN``
``int | None``          ``3`` and ``null``
``list[float]``         ``[0.5, 3]``
an enum                 one of its values, as text
======================= ==============================================================

A parameter without a default must be in the config. A misspelled name is an error. A limit
such as "at least 1" can be a part of the type: ``Annotated[int, Field(ge=1)]``, with ``Field``
from ``pydantic``. If a limit depends on another parameter, the component checks it itself and
raises a ``ValueError``.

Three keywords are not parameters. The library supplies them if the function asks for them,
and a config cannot set them:

``space``
   The search space of the run.
``rng``
   A NumPy generator, for all random numbers the component needs.
``seed``
   An integer, for libraries that take a seed instead of a generator.

Spaces and problems do not get them.


Optional packages
-----------------

SAMAbench imports every file of a package to find its components. A file that imports a
package the user has not installed would therefore break the whole role. Import such a
package inside the function, and name the extra that installs it:

.. code-block:: python

   @surrogates.register("my_surrogate", example={}, extra="surrogates")
   def create_my_surrogate(*, seed):
       import tabpfn

       return MySurrogate(tabpfn, seed)

Someone who chooses this component without the package is told to install
``samabench[surrogates]``. Everyone else is not affected.


Testing it
----------

Some tests apply to every component of a role. They find a new component by themselves and
build it from its ``example``:

.. code-block:: bash

   uv run pytest tests/unit/contracts

They check, for example, that an optimizer proposes the right number of candidates inside
the search space, that the same seed gives the same result, and that the file and the
component have the same name. A component that needs an optional package is always listed as
skipped, so it needs a test of its own, as in ``tests/unit/test_bbob.py`` and
``tests/integration/test_tabicl.py``.

What is special about the component, such as the values a problem returns, needs a test of
its own.


Guides
------

.. toctree::
   :maxdepth: 1

   extending/adding_optimizers
   extending/adding_problems
   extending/adding_strategies
   extending/adding_surrogates
