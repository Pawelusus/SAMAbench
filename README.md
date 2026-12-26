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

```bash
uv run samabench examples/sphere_random_search.json
```

The command prints a summary. If the run fails, it prints an issue code and a message instead, and exits with code 2.

Two runs of the same config write identical `evaluations.jsonl` files on the same machine with the same software.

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
