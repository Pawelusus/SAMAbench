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
