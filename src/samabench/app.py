"""Builds the components a config names, prepares the output folder and runs."""

import platform
import sys
from pathlib import Path

from samabench import __version__
from samabench.config.loader import load_config
from samabench.errors import ConfigurationError, IssueCode, OutputError
from samabench.output.atomic import atomic_json
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.registry.builtins import optimizers, problems, spaces
from samabench.runner.experiment import Runner, Summary
from samabench.runner.seeding import role_streams

RUN_FILES = (
    "resolved-config.json",
    "provenance.json",
    "evaluations.jsonl",
    "predictions.jsonl",
    "surrogate-updates.jsonl",
    "final.json",
    "failed.json",
    "snapshots",
)


def _claim_output_folder(out: Path) -> None:
    """Reserve ``out`` for this run, or refuse it when it holds files of another run."""
    try:
        used = [name for name in RUN_FILES if (out / name).exists()]
        if not used:
            out.mkdir(parents=True, exist_ok=True)
            try:
                # Of two runs that start together, only one can create this file.
                with (out / "evaluations.jsonl").open("x"):
                    pass
            except FileExistsError:
                used = ["evaluations.jsonl"]
    except OSError as exc:
        raise OutputError(
            IssueCode.OUTPUT_ERROR, f"cannot create output folder {out}: {exc}"
        ) from exc
    if used:
        raise ConfigurationError(
            IssueCode.INVALID_OUTPUT_CONFIGURATION,
            f"output folder {out} already holds the files of a run "
            f"({', '.join(used)}); choose another folder",
        )


def run_from_config(path: Path) -> Summary:
    """Run the experiment that the config file at ``path`` describes."""
    conf = load_config(path)
    space = spaces.create(conf.space.name, conf.space.parameters)
    problem = problems.create(conf.problem.name, conf.problem.parameters)
    stream = role_streams(conf.experiment.seed)["optimizer"]
    optimizer = optimizers.create(
        conf.optimizer.name,
        conf.optimizer.parameters,
        space=space,
        rng=stream.rng,
        seed=stream.seed,
    )
    out = conf.experiment.output_dir
    _claim_output_folder(out)
    atomic_json(out / "resolved-config.json", conf.model_dump(mode="json"))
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
