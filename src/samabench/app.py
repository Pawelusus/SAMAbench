"""Builds the components a config names, prepares the output folder and runs."""

import platform
import sys
from dataclasses import asdict
from pathlib import Path

from samabench import __version__
from samabench.config.loader import load_config
from samabench.output.atomic import atomic_json
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.registry.builtins import optimizers, problems, spaces
from samabench.runner.experiment import Runner, Summary


def run_from_config(path: Path) -> Summary:
    """Run the experiment that the config file at ``path`` describes."""
    conf = load_config(path)
    space = spaces.create(conf.space.name, **conf.space.parameters)
    problem = problems.create(conf.problem.name, **conf.problem.parameters)
    optimizer = optimizers.create(
        conf.optimizer.name,
        space=space,
        seed=conf.experiment.seed,
        **conf.optimizer.parameters,
    )
    out = conf.experiment.output_dir
    out.mkdir(parents=True, exist_ok=True)
    resolved = asdict(conf)
    resolved["experiment"]["output_dir"] = str(conf.experiment.output_dir)
    atomic_json(out / "resolved-config.json", resolved)
    atomic_json(
        out / "provenance.json",
        {
            "samabench_version": __version__,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "seed": conf.experiment.seed,
        },
    )
    return Runner(
        conf,
        space,
        problem,
        optimizer,
        EvaluationWriter(out / "evaluations.jsonl"),
        RunWriters(out),
    ).run()
