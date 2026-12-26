# SAMAbench

A benchmark library for metaheuristic optimizers assisted by surrogate models. It currently runs one kind of experiment, without a surrogate: random search on the Sphere problem.

## Install

SAMAbench supports Python 3.11 and newer. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Pawelusus/SAMAbench.git
cd SAMAbench
uv sync
```

## Run an experiment

One JSON file describes one experiment:

```json
{
  "schema_version": 2,
  "experiment": {
    "name": "sphere_random_search",
    "seed": 12345,
    "evaluation_budget": 100,
    "snapshot_interval": 2,
    "output_dir": "output"
  },
  "problem": {"name": "sphere", "parameters": {"dimension": 2}},
  "initial_design": {"name": "latin_hypercube", "parameters": {"size": 20}},
  "optimizer": {"name": "random_search", "parameters": {"batch_size": 10}},
  "strategy": {"name": "baseline", "parameters": {}}
}
```

It first evaluates the 20 candidates of the initial design. Then the optimizer proposes 10 candidates per iteration, until the budget of 100 evaluations is used. [The config file](docs/source/configuration.rst) explains every setting.

```bash
uv run samabench examples/sphere_random_search.json
```

The command prints a summary. If the run fails, it prints an issue code and a message instead, and exits with code 2.

Two runs of the same config write identical `evaluations.jsonl` files on the same machine with the same software.

### From Python

`run_experiment` takes the path of a config file, or its content as a dictionary, and returns the summary:

```python
from samabench import run_experiment

summary = run_experiment("examples/sphere_random_search.json")
print(summary.best_objective, summary.best_candidate)
```

[Running experiments](docs/source/usage.rst) shows how to run one experiment per seed and how to handle a failed run.

### Several experiments at once

One run evaluates one candidate at a time. To use more cores, start several runs at the same time, for example one per seed, each with an `output_dir` of its own. Limit each run to one thread, or they slow each other down:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run samabench seed-1.json &
uv run samabench seed-2.json &
wait
```

## Output folder

The run writes these files to the config's `output_dir`:

| File | Content |
|---|---|
| `resolved-config.json` | The config the run used |
| `provenance.json` | Random seeds, software versions, hardware and thread settings, start and end time |
| `evaluations.jsonl` | One line per objective evaluation |
| `snapshots/` | Progress after every `snapshot_interval` iterations; `null` switches snapshots off |
| `final.json` | The result of a completed run |
| `failed.json` | The reason a run failed |

**Every run needs a folder of its own.** A run refuses to start when `output_dir` already holds any of these files, so results of different runs never mix. Choose a new folder, or delete the old one first. Other files in the folder do not matter.

A folder with neither `final.json` nor `failed.json` belongs to a run that is still going or was killed. A run cannot be resumed.

## Test

```bash
uv run pytest
```

## Documentation

The documentation is built with [Sphinx](https://www.sphinx-doc.org/) from the files in `docs/source/`:

```bash
uv run sphinx-build docs/source docs/build/html
```

Open the result in a browser:

| System | Command |
|---|---|
| Linux | `xdg-open docs/build/html/index.html` |
| Windows | `start docs\build\html\index.html` |

Build again after a change. If the menu is out of date, add `-E` to the build command, which makes Sphinx read every page again.
