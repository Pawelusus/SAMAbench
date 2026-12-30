# SAMAbench

A benchmark library for metaheuristic optimizers assisted by surrogate models. It currently runs random search, a genetic algorithm or differential evolution, with or without a surrogate. The problems are four test functions (Sphere, Rastrigin, Ackley and Rosenbrock), a simulated beam from engineering, and optionally a simulated battery cell, a simulated splitter for light and the 24 functions of COCO's suite `bbob`.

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
uv run samabench run examples/sphere_random_search.json
```

The command prints a summary. If the run fails, it prints an issue code and a message instead, and exits with code 2.

The folder `examples/` has more configs. `sphere_ga_baseline.json` uses a genetic algorithm, and `sphere_ga_ib_rbf.json` adds a surrogate to it, so that only the most promising candidates are evaluated. In `sphere_ga_ps_rbf.json`, the genetic algorithm also proposes three times as many candidates for the surrogate to choose from. `sphere_ga_ps_kriging.json` does the same with another surrogate, and `sphere_ga_ps_svc.json` with one that only tells good candidates from bad ones. In `sphere_ga_gb_rbf.json`, the genetic algorithm works with predictions alone for two of three generations. `sphere_de_ps_rbf.json` is like `sphere_ga_ps_rbf.json`, but with differential evolution.

Two runs of the same config write identical `evaluations.jsonl` files on the same machine with the same software.

### From Python

`run_experiment` takes the path of a config file, or its content as a dictionary, and returns the summary:

```python
from samabench import run_experiment

summary = run_experiment("examples/sphere_random_search.json")
print(summary.best_objective, summary.best_candidate)
```

[Running experiments](docs/source/usage.rst) shows how to try several settings and how to handle a failed run.

### Many runs at once

With `--output`, the command takes many configs, or folders with configs. It runs each one with several seeds, and several runs at the same time:

```bash
uv run samabench run configs/ --seeds 1-10 --at-once 4 --output output/study
```

Each run writes to a folder of its own, such as `output/study/sphere_ga/seed-1`. Ctrl+C stops all runs, and the same command continues: finished runs are skipped, the others start from the beginning. Without `--seeds`, every config runs once, with the seed written in it. [Many runs with one command](docs/source/usage.rst) explains all options.

### Compare the results

```bash
uv run samabench compare output/study
```

For each problem, this prints which setup (surrogate, strategy, optimizer and so on) found the best values, whether the first one is significantly better than the others, and how often and how fast each one reached a common target. For several problems, it also prints the average places. `--where surrogate=rbf` compares only some of the runs, `--pairs` tests every setup against every other, `--by surrogate` compares the surrogates in setups that are equal in everything else, `--times` also shows how long the surrogates and the evaluations took, `--ranking` how well the surrogates told good candidates from bad ones (after `samabench calculate-fitness output/study`), and `--latex tables` also writes the tables for LaTeX. [Comparing runs](docs/source/comparing.rst) and [Comparing one part of the setup](docs/source/grouping.rst) explain every number.

### Plot the results

```bash
uv sync --extra surrogates --extra plots
uv run samabench plot output/study --kind curves --output plots/curves.pdf
```

This draws the best value after each evaluation, with a page for each problem. `--kind boxes` shows the final result of every run, `--kind times` how long the surrogates and the evaluations took, `--kind ranking` how well the surrogates ranked candidates, and `--kind heatmap --rows surrogate --columns strategy` how well every combination of the two worked over all problems. `--where` chooses runs as above, `--best surrogate` shows only the best setup of each surrogate, and `--split strategy` gives every strategy a plot of its own. The first command installs matplotlib; name all other extras that you use too, because uv removes the packages of every extra that you leave out. [Plotting runs](docs/source/plotting.rst) explains how to read the plots.

## Output folder

The run writes these files to the config's `output_dir`:

| File | Content |
|---|---|
| `resolved-config.json` | The config the run used, with every parameter |
| `provenance.json` | Random seeds, software versions, all settings of the surrogate, hardware and thread settings, start and end time |
| `evaluations.jsonl` | One line per objective evaluation |
| `predictions.jsonl` | One line per prediction, only with a surrogate |
| `surrogate-updates.jsonl` | One line per surrogate fit, only with a surrogate |
| `snapshots/` | Progress after every `snapshot_interval` iterations; `null` switches snapshots off |
| `final.json` | The result of a completed run |
| `failed.json` | The reason a run failed |
| `how-it-ran.json`, `run.log` | Only if the run was one of many: the runs at once and threads, and what the run printed |

**Every run needs a folder of its own.** A run refuses to start when `output_dir` already holds any of these files, so results of different runs never mix. Choose a new folder, or delete the old one first. Other files in the folder do not matter.

A folder with neither `final.json` nor `failed.json` belongs to a run that is still going or was killed. A run cannot be resumed.

## Optional: TabPFN

The surrogates `tabpfn` and `tabpfn_classifier` use [TabPFN 3.5](https://github.com/PriorLabs/TabPFN), a trained neural network. They need extra packages and a file with its weights, which is the same for both.

**Read the [licence of its weights](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE) first.** It allows only non-commercial use outside of production, also for the predictions. It is not available to consumers, as German law defines them, and by accepting it you confirm that you act for professional purposes.

```bash
uv sync --extra surrogates
uv run python -c "from samabench.surrogates.tabpfn import ensure_weights; ensure_weights()"
```

The first command installs the packages, a download of about 3 GB on Linux. A later `uv sync` without `--extra surrogates` removes them again.

The second one downloads the weights of the fast model, a file of 334 MB. It opens a browser, where you log in to Prior Labs and accept the licence. On a machine without a browser, set `TABPFN_TOKEN` to the API key of a Prior Labs account that has accepted the licence, or copy the file from another machine. If the file is missing, the error message says where it belongs.

The model runs on your own computer. After the download, it needs no internet connection, and there is no limit on how often you use it. This is a small example:

```bash
uv run samabench run examples/sphere_ga_ib_tabpfn.json
```

There is also a normal model, which is larger and slower. To use it, set `"model": "normal"` in the `parameters` of the surrogate. Its weights are a file of their own, of 876 MB:

```bash
uv run python -c "from samabench.surrogates.tabpfn import ensure_weights; ensure_weights('normal')"
```

## Optional: TabICL

The surrogates `tabicl` and `tabicl_classifier` use [TabICL 2](https://github.com/soda-inria/tabicl), another trained neural network. They need the same extra packages as `tabpfn` and a file with weights each, but no account. The [weights](https://huggingface.co/jingang/TabICL) have the BSD 3-Clause licence.

```bash
uv sync --extra surrogates
uv run python -c "from samabench.surrogates.tabicl import ensure_weights; ensure_weights()"
```

The second command downloads the weights of `tabicl`, a file of 114 MB, to the cache folder of Hugging Face. After that, the model needs no internet connection. This is a small example:

```bash
uv run samabench run examples/sphere_ga_ib_tabicl.json
```

`tabicl_classifier` has a file of its own, of 110 MB:

```bash
uv run python -c "from samabench.surrogates.tabicl import ensure_weights; ensure_weights('classifier')"
```

## Optional: COCO's test functions

The problem `bbob` gives you the 24 test functions with which [COCO](https://coco-platform.org/) compares optimizers. They need one more extra. Name all others that you use too, because uv removes the packages of every extra that you leave out:

```bash
uv sync --extra surrogates --extra plots --extra coco
uv run samabench run examples/bbob_ga_ps_rbf.json
```

[Components](docs/source/components.rst) explains the functions and their instances.

`samabench compare-coco output/study --output study.html --published lmm-CMA-ES_auger` shows finished runs on these functions next to published results, with numbers and COCO's own plots on a single page. `samabench export-coco` writes the runs in COCO's file format instead. See [Comparing with published results](docs/source/coco.rst).

## Optional: The battery

The problem `battery_design` looks for the layers of a battery cell that deliver the most energy for their size. [PyBaMM](https://pybamm.org/) simulates each cell. With the parameter `cycles`, the cell ages first, which takes longer. `discharges` sets the currents and temperatures at which the energy is measured. The problem needs an extra too:

```bash
uv sync --extra surrogates --extra plots --extra coco --extra battery
uv run samabench run examples/battery_ga_ps_rbf.json
```

[A battery cell](docs/source/components/battery_design.rst) explains the problem, its variables and where they come from.

## Optional: The splitter

The problem `light_splitter` looks for the shape that loses the least light where one strip of silicon divides into two. [BeamZ](https://github.com/beamzorg/beamz) simulates each shape. The parameters `widths`, `length` and `gap` set the number of variables, the length of the splitter and the space between the two strips. The problem needs an extra too:

```bash
uv sync --extra surrogates --extra plots --extra coco --extra battery --extra splitter
uv run samabench run examples/splitter_ga_ps_rbf.json
```

[A splitter for light](docs/source/components/light_splitter.rst) explains the problem, its variables and where they come from.

## Test

```bash
uv run pytest
```

This leaves out the slow tests, which use the real TabPFN and TabICL models and simulate battery cells and splitters. They need the packages of `surrogates`, `battery` and `splitter` and the weights of the models, and run only if you ask for them:

```bash
uv run pytest -m slow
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
