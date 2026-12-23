# SAMAbench

A benchmark library for metaheuristic optimizers assisted by surrogate models. It currently runs one kind of experiment, without a surrogate:

```text
strict JSON configuration -> ContinuousBox -> Sphere -> seeded RandomSearch
-> measured archive -> evaluations.jsonl -> periodic snapshots -> final.json
```

Snapshots are observational and always contain `"resumable": false`. There is no snapshot reader, resume command, checkpoint loader, or recovery protocol.

## Run

```bash
python -m samabench.cli examples/sphere_random_search.json
```

## Test

```bash
python -m pytest
```
