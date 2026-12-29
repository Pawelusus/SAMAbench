Optimizers
==========

An optimizer proposes candidates and learns from their fitness. After the initial design,
every candidate of a run comes from it.


``random_search``
-----------------

Draws every candidate at random and ignores all results. It shows how much better a real
optimizer is than chance.

``batch_size``
   The number of candidates it proposes at a time, at least 1. The default is 1.


``genetic_algorithm``
---------------------

Keeps a population of good candidates and makes new ones from them. It starts with the
best candidates of the initial design. In each generation, every member of the
population is a parent once:

- Most parents form random pairs. Each pair has two children that lie between their
  parents or a little outside.
- Each of the others has one child, a copy in which some variables have new random
  values.

The best of the parents and children form the next population.

``population_size``
   The number of candidates in the population, and in each generation. At least 2, by
   default 40. The initial design needs at least as many candidates.
``crossover_fraction``
   The share of the parents that form pairs, from 0 to 1. The default is 0.7.
``blend_gamma``
   How far the children of a pair may lie outside the range between their parents, as a
   share of that range. At least 0, by default 0.4.
``gene_mutation_rate``
   How likely each variable of a copy is to get a new value, from 0 to 1. The default is
   0.3.

With few variables, many copies do not change at all: with the default rate, 49 % of
them for 2 variables, 17 % for 5 and 3 % for 10. They are evaluated all the same, so they
use up some of the budget.

If a strategy tells it predicted values, they count as much as measured ones. A candidate
whose prediction is far too good can stay in the population to the end of the run without
ever being evaluated. This never affects the best result a run reports, which is always a
measured one.


``differential_evolution``
--------------------------

Keeps a population of good candidates and moves them by the differences between them. It
starts with the best candidates of the initial design. In each generation, every member
of the population is the parent of one child:

- Three other random members form a mutant: the first one plus the difference between the
  second and the third, multiplied by ``scale_factor``.
- The child takes some variables from the mutant and the others from its parent.
- The child replaces its parent if it is better. It does not compete with the rest of the
  population.

This variant is called ``rand/1/bin``. The closer the members of the population are to
each other, the smaller the steps get.

``population_size``
   The number of candidates in the population, and in each generation. At least 4, by
   default 40. The initial design needs at least as many candidates.
``scale_factor``
   What the difference between two members is multiplied by, often called F. Above 0 and
   at most 2, by default 0.5. Higher values search more widely.
``crossover_rate``
   How likely each variable of a child is to come from the mutant, often called CR. From
   0 to 1, by default 0.9. One random variable always comes from the mutant. Low values
   suit problems whose variables do not depend on each other.

If a value of a child is outside the bounds, the child gets the value halfway between its
parent and the bound instead.

Predicted values count as much as measured ones here too, with the same consequence as in
``genetic_algorithm``.
