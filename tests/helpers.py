import json
from pathlib import Path
from typing import Any

from samabench.config.loader import load_config
from samabench.output.atomic import atomic_json
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.registry.builtins import optimizers, spaces
from samabench.runner.experiment import Runner
from samabench.runner.seeding import role_streams


def config(
    path: Path, out: Path, iterations: int = 5, interval: int | None = 2
) -> dict[str, Any]:
    d = {
        "schema_version": 1,
        "experiment": {
            "name": "test",
            "seed": 7,
            "iterations": iterations,
            "snapshot_interval": interval,
            "output_dir": str(out),
        },
        "space": {
            "name": "continuous_space",
            "parameters": {"lower": [-1, -1], "upper": [1, 1]},
        },
        "problem": {"name": "sphere", "parameters": {"dimension": 2}},
        "optimizer": {"name": "random_search", "parameters": {"batch_size": 1}},
    }
    path.write_text(json.dumps(d))
    return d


def make_runner(
    path: Path,
    problem: Any,
    *,
    iterations: int = 4,
    interval: int | None = 1,
    batch_size: int = 1,
) -> tuple[Runner, Path]:
    out = path.parent / "out"
    data = config(path, out, iterations, interval)
    data["optimizer"]["parameters"]["batch_size"] = batch_size
    path.write_text(json.dumps(data))
    cfg = load_config(path)
    space = spaces.create(cfg.space.name, cfg.space.parameters)
    optimizer = optimizers.create(
        cfg.optimizer.name,
        cfg.optimizer.parameters,
        space=space,
        rng=role_streams(cfg.experiment.seed)["optimizer"].rng,
    )
    # The runner only fills in the end time; collecting the rest here would be slow.
    atomic_json(out / "provenance.json", {"experiment": {"ended_utc": None}})
    return Runner(
        cfg,
        space,
        problem,
        optimizer,
        EvaluationWriter(out / "evaluations.jsonl"),
        RunWriters(out),
    ), out
