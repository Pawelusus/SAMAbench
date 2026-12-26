Components
==========

These components come with SAMAbench. A config chooses one per role, by name and with its
parameters:

.. code-block:: json

   {"name": "latin_hypercube", "parameters": {"size": 20}}

.. note::

   Runs only use a search space, a problem and an optimizer for now. The initial designs
   and strategies cannot be chosen in a config yet.

To add a component of your own, see :doc:`extending`.


Search spaces
-------------

``continuous_space``
   Every variable is a number between two bounds, the bounds included.

   ``lower``, ``upper``
      Two lists with one bound per variable. Each lower bound is below its upper one.


Problems
--------

``sphere``
   Minimizes the sum of squares of all variables. The best value is 0, where every variable
   is 0.

   ``dimension``
      The number of variables, at least 1. The search space needs just as many.

A problem also names the search space it is normally used with. For ``sphere``, that is a
``continuous_space`` from -5 to 5 in every variable.


Initial designs
---------------

An initial design chooses the candidates that are evaluated first, before the optimizer
proposes any. All designs have one parameter:

``size``
   The number of candidates, at least 1.

=================== =====================================================================
Name                How it chooses
=================== =====================================================================
``uniform``         Every candidate is random and independent of the others. By chance,
                    some regions get many candidates and others none.
``latin_hypercube`` The range of every variable is cut into ``size`` equal parts, and
                    each part is used exactly once.
``sobol``           A Sobol sequence, which fills the space evenly. ``size`` has to be a
                    power of two, such as 16 or 32.
=================== =====================================================================


Optimizers
----------

``random_search``
   Draws every candidate at random and ignores all results. It shows how much better a real
   optimizer is than chance.

   ``batch_size``
      The number of candidates it proposes at a time, at least 1. The default is 1.


Strategies
----------

``baseline``
   Every proposed candidate gets an objective evaluation. It uses no surrogate and has no
   parameters.
