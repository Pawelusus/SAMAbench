Initial designs
===============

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
