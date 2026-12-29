import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from samabench.config.loader import load_config
from samabench.runner.build import build_components
from samabench.runner.experiment import Runner

EXAMPLES = Path(__file__).parents[1] / "examples"

# The sections that turn a config into one with a surrogate.
WITH_SURROGATE: dict[str, Any] = {
    "strategy": {
        "name": "individual_based",
        "parameters": {"evaluations_per_iteration": 1},
    },
    "surrogate": {"name": "rbf", "parameters": {}},
    "normalization": {"features": "unit_cube", "targets": "standard"},
    "training_strategy": {"name": "every_iteration", "parameters": {}},
    "archive_management": {"name": "most_recent", "parameters": {"max_size": 20}},
}


def config(
    path: Path,
    out: Path,
    *,
    budget: int = 5,
    interval: int | None = 2,
    batch_size: int = 1,
) -> dict[str, Any]:
    """Write a valid config whose initial design is as large as every later batch."""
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
        "initial_design": {"name": "uniform", "parameters": {"size": batch_size}},
        "optimizer": {
            "name": "random_search",
            "parameters": {"batch_size": batch_size},
        },
        "strategy": {"name": "baseline", "parameters": {}},
    }
    path.write_text(json.dumps(d))
    return d


def named(name: str, **parameters: Any) -> dict[str, Any]:
    """Write the section of a config that chooses a component."""
    return {"name": name, "parameters": parameters}


def example(name: str, out: Path) -> dict[str, Any]:
    """Read an example config, but let it write to another folder."""
    data: dict[str, Any] = json.loads((EXAMPLES / f"{name}.json").read_text())
    data["experiment"]["output_dir"] = str(out)
    return data


def make_runner(folder: Path, problem: Any, **settings: Any) -> tuple[Runner, Path]:
    """Build a run of a valid config, but with a problem that no config can name."""
    out = folder / "out"
    config(folder / "config.json", out, **settings)
    conf = load_config(folder / "config.json")
    return Runner(conf, replace(build_components(conf), problem=problem)), out


def write_run(
    folder: Path,
    objectives: Sequence[float] = (3, 1, 2),
    *,
    seed: int = 1,
    started: str = "2026-01-01T00:00:00+00:00",
    direction: str = "minimize",
    **sections: Any,
) -> Path:
    """Write the files of a finished run with a surrogate that a comparison reads."""
    folder.mkdir(parents=True)
    path = folder / "resolved-config.json"
    data = config(path, folder, budget=len(objectives)) | WITH_SURROGATE | sections
    data["experiment"]["seed"] = seed
    provenance = {
        "experiment": {
            "started_utc": started,
            "source": {"git_commit": "0123456789", "uncommitted_changes": False},
        },
        "software": {"packages": {"samabench": "0.2.0", "scipy": "1.18.1"}},
        "surrogate": data["surrogate"]
        and {
            "model_id": "some model",
            "revision": "1.18.1",
            "backend": "scipy",
            "device": "cpu",
        },
        "hardware": {"cpu_model": "some processor"},
    }
    final = {
        "experiment": {"objective_direction": direction},
        "progress": {"objective_evaluations": len(objectives)},
        "evaluation_seconds": 0.3,
        "surrogate_seconds": data["surrogate"] and {"fit": 0.6, "predict": 0.9},
    }
    contents = {
        path.name: data,
        "how-it-ran.json": {"runs_at_once": 4, "threads": 1},
        "provenance.json": provenance,
        "final.json": final,
    }
    for name, content in contents.items():
        (folder / name).write_text(json.dumps(content))
    lines = [json.dumps({"objective": value}) + "\n" for value in objectives]
    (folder / "evaluations.jsonl").write_text("".join(lines))
    return folder


def write_ranked_run(
    folder: Path,
    *iterations: Iterable[tuple[float, float, bool]],
    scores: bool = False,
    **options: Any,
) -> Path:
    """Write a finished run whose missing fitness values are calculated.

    Each iteration has one tuple for every candidate: its prediction, its real fitness and
    whether the run evaluated it.
    """
    objectives: list[float] = []
    predictions: list[dict[str, Any]] = []
    calculated: list[dict[str, float]] = []
    for iteration, candidates in enumerate(iterations, start=2):
        for prediction, fitness, evaluated in candidates:
            number = len(predictions) + 1
            if evaluated:
                maximized = options.get("direction") == "maximize"
                objectives.append(-fitness if maximized else fitness)
            else:
                calculated.append({"prediction_id": number, "fitness": fitness})
            predictions.append(
                {
                    "prediction_id": number,
                    "iteration": iteration,
                    "generation": 1,
                    "predicted_fitness": None if scores else prediction,
                    "predicted_score": prediction if scores else None,
                    "evaluation_id": len(objectives) if evaluated else None,
                }
            )
    write_run(folder, objectives, **options)
    for name, rows in (
        ("predictions", predictions),
        ("calculated-fitness", calculated),
    ):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / f"{name}.jsonl").write_text(text)
    return folder
