SAMAbench
=========

SAMAbench compares optimizers that are assisted by surrogate models. Such an optimizer is meant
for problems where a single evaluation takes long, such as a simulation. A surrogate learns from
the evaluations made so far and predicts which new candidates are worth one.

One config file describes one experiment: a problem, an optimizer, a surrogate, and the rules
by which they work together. SAMAbench runs it, saves everything that happened, and compares
the results of many runs in tables and plots.

Start with the :doc:`quickstart`.

.. toctree::
   :maxdepth: 2
   :caption: Using it

   quickstart
   usage
   configuration
   components
   output
   comparing
   grouping
   plotting
   coco
   reproducibility

.. toctree::
   :maxdepth: 2
   :caption: How it works

   architecture
   surrogates

.. toctree::
   :maxdepth: 2
   :caption: Extending it

   extending
   api/index
