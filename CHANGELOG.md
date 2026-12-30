## v0.3.0 (2026-12-30)

### BREAKING CHANGE

- "samabench config.json" becomes "samabench run config.json"
- "samabench config.json" becomes "samabench run config.json"

### Feat

- **problems**: add widths, length and gap to light_splitter
- **problems**: add bars and material_limit to cantilever_beam
- **problems**: add discharges to battery_design
- **cli**: show runs next to published results on one page
- **cli**: export runs to COCO
- **analysis**: name folders after setups
- **cli**: draw how well surrogates rank candidates
- **cli**: show how well surrogates rank candidates
- **cli**: calculate the fitness of predicted candidates
- **cli**: draw a heat map of two parts
- **cli**: compare the values of one part
- **analysis**: test two sides over several groups
- **cli**: show the average places over all problems
- **cli**: test every setup against every other
- **cli**: test the first setup against the others
- **analysis**: test the difference between setups
- **cli**: show only the best setups in plots
- **cli**: draw the times as bars
- **cli**: draw the final results as boxes
- **cli**: draw the curves of finished runs
- **analysis**: choose what every setup looks like in a plot
- **problems**: add light_splitter
- **problems**: add battery_design
- **surrogates**: make the settings of tabicl and tabpfn configurable
- **surrogates**: make the settings of svc configurable
- **surrogates**: make the settings of rbf configurable
- **surrogates**: add random_forest
- **surrogates**: add kriging
- save every setting of the surrogate
- **cli**: add --times to compare
- **analysis**: compare the times of runs
- save how long the evaluations took
- **analysis**: name COCO's functions by their numbers
- **problems**: add bbob, the functions of COCO
- **problems**: add cantilever_beam
- **cli**: compare runs with "samabench compare"
- **analysis**: write the tables for LaTeX
- **analysis**: say which runs used different software
- **analysis**: compare the final results of setups
- **analysis**: name setups by what makes them different
- **analysis**: choose runs with filters
- **analysis**: read the results of many runs
- **analysis**: tell problems and setups apart
- **cli**: run many configs with "samabench run"
- **batch**: run many experiments at once
- **batch**: find and check the runs of many configs
- **cli**: start an experiment with "samabench run"
- **cli**: run many configs with "samabench run"
- **batch**: run many experiments at once
- **batch**: find and check the runs of many configs
- **cli**: start an experiment with "samabench run"
- **optimizers**: add differential_evolution
- **surrogates**: add tabpfn_classifier
- **surrogates**: add tabicl_classifier
- **surrogates**: add svc
- **managed**: save scores and select by them
- **runner**: refuse scores where fitness is needed
- **managed**: fit a surrogate to good and bad measurements
- **surrogates**: add a base class for surrogates that return scores
- **managed**: decide which measurements are good
- **surrogates**: choose between two models of tabpfn
- **problems**: add rosenbrock
- **problems**: add ackley
- **problems**: add rastrigin
- **problems**: move the default space of sphere off its best point
- **surrogates**: check the weight file of tabicl before a run
- **surrogates**: add the tabicl surrogate
- **strategies**: add generation_based
- **strategies**: let preselection select within groups
- **strategies**: add preselection
- **runner**: name the strategy and the optimizer that do not fit together
- **runner**: warn at the end of a run about skipped fits
- **runner**: name the surrogate model in the provenance
- **runner**: run experiments with a surrogate
- **runner**: check how many measurements a surrogate gets
- **runner**: build the surrogate that a config names
- **config**: accept the sections of a surrogate
- **strategies**: add the individual-based strategy
- **optimizers**: let the genetic algorithm propose larger generations
- **optimizers**: refuse impossible settings of the genetic algorithm
- **optimizers**: add the genetic algorithm
- **surrogates**: check the weight file of tabpfn before a run
- **surrogates**: add the tabpfn surrogate
- **surrogates**: refuse measurements that rbf cannot learn from
- **surrogates**: add the rbf surrogate
- **managed**: save the predictions of a failed iteration
- **managed**: save every prediction with its evaluation
- **managed**: allow generations that are only predicted
- **managed**: tell the optimizer the predicted fitness
- **managed**: show the strategy the predicted fitness
- **managed**: skip a fit that the surrogate cannot do
- **managed**: predict with the fitted surrogate
- **managed**: fit the surrogate when it is due
- **managed**: scale candidates and fitness for the surrogate
- **managed**: check and time every call to the surrogate
- **core**: add the surrogate interface
- **archive-management**: add a rule that selects the closest
- **archive-management**: add a rule that selects the best
- **archive-management**: add a rule that selects the newest
- **archive-management**: add a rule that selects all measurements
- **core**: add the archive management interface
- **training**: add a strategy that counts iterations
- **training**: add a strategy that counts evaluations
- **training**: add a strategy that fits in every iteration
- **core**: add the training strategy interface

### Fix

- **batch**: delete the temporary files of a stopped run
- accept the saved config of every problem

### Refactor

- **analysis**: collect the results apart from the tables
- **surrogates**: state the type of the model setting of tabpfn

## v0.2.0 (2026-12-27)

### Feat

- **api**: run an experiment from Python
- **runner**: report a run that cannot write its files as failed
- **runner**: run experiments with the managed algorithm
- **runner**: refuse components that do not fit together
- **config**: choose an initial design and a strategy
- **config**: limit a run by its objective evaluations
- **output**: report why a run failed
- **output**: write the final result of a run
- **output**: write snapshots of a run's progress
- **output**: write the records of a run through one writer
- **strategies**: register the baseline strategy
- **initial-designs**: register the three designs
- **optimizers**: let random search propose any number of candidates
- **problems**: give sphere a dimension and a default space
- **spaces**: replace continuous_box with continuous_space
- **managed**: show the strategy the optimizer's groups
- **managed**: refuse invalid decisions of a strategy
- **managed**: iterate until the budget is used
- **managed**: run the initial design
- **managed**: evaluate candidates one at a time
- **archive**: give a read-only view of all measurements
- **archive**: store one measurement at a time
- **core**: add a checked conversion to whole numbers
- **registry**: add registries for the other roles
- **registry**: find components in the package of their role
- **registry**: report a missing optional package
- **registry**: register components with a decorator
- **registry**: check parameters against the types of the factory
- **strategies**: add the baseline strategy
- **core**: add the strategy interface
- **core**: add a read-only view of the archive
- **core**: add the run writer interface
- **core**: add the optimizer interface and its base class
- **core**: add the problem interface
- add uniform, Latin hypercube and Sobol initial designs
- **spaces**: add a continuous space that works on matrices
- **core**: add array types with a checked conversion
- **output**: add records of predictions and surrogate updates
- record the full provenance of a run
- give every component role its own random stream
- rank measurements by fitness, so problems can be maximized
- **registry**: keep the library's keywords apart from config parameters
- **config**: validate the config file with pydantic
- **cli**: run an experiment from a config file
- add the measured archive and output writers
- add sphere, random search and their registry
- **config**: add strict config loading

### Fix

- refuse an output folder that already holds a run
- **runner**: keep measurements and report the error when a component fails
- **archive**: check a whole batch before storing any of it
- **output**: report every folder problem as an output error

### Refactor

- **cli**: run experiments through the Python function
- **runner**: keep candidates as arrays
- share the error handling around component calls
- **config**: move ComponentConfig into core
- **core**: rename enums.py to constants.py
- **output**: share one JSONL writer
- move the measurement record into core
- remove placeholder modules
- **cli**: add base for cli
- add structure of library, empty files to be implemented
