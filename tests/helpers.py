import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from samabench.config.loader import load_config
from samabench.output.atomic import atomic_json
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.runner.build import build_components
from samabench.runner.experiment import Runner


def config(
    path: Path, out: Path, budget: int = 5, interval: int | None = 2
) -> dict[str, Any]:
    d = {
        "schema_version": 2,
        "experiment": {
            "name": "test",
            "seed": 7,
            "evaluation_budget": budget,
            "snapshot_interval": interval,
            "output_dir": str(out),
        },
        "problem": {"name": "sphere", "parameters": {"dimension": 2}},
        "space": {
            "name": "continuous_space",
            "parameters": {"lower": [-1, -1], "upper": [1, 1]},
        },
        "initial_design": {"name": "uniform", "parameters": {"size": 1}},
        "optimizer": {"name": "random_search", "parameters": {"batch_size": 1}},
        "strategy": {"name": "baseline", "parameters": {}},
    }
    path.write_text(json.dumps(d))
    return d


def make_runner(
    path: Path,
    problem: Any,
    *,
    budget: int = 4,
    interval: int | None = 1,
    batch_size: int = 1,
) -> tuple[Runner, Path]:
    out = path.parent / "out"
    data = config(path, out, budget, interval)
    data["optimizer"]["parameters"]["batch_size"] = batch_size
    path.write_text(json.dumps(data))
    cfg = load_config(path)
    parts = replace(build_components(cfg), problem=problem)
    # The runner only fills in the end time; collecting the rest here would be slow.
    atomic_json(out / "provenance.json", {"experiment": {"ended_utc": None}})
    return Runner(
        cfg,
        parts.space,
        parts.problem,
        parts.optimizer,
        EvaluationWriter(out / "evaluations.jsonl"),
        RunWriters(out),
    ), out
