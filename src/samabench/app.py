"""Builds the components a config names, prepares the output folder and runs."""

from pathlib import Path

from samabench.config.loader import load_config
from samabench.errors import ConfigurationError, IssueCode, OutputError
from samabench.output.atomic import atomic_json
from samabench.output.evaluations import EvaluationWriter
from samabench.output.writers import RunWriters
from samabench.registry.builtins import optimizers, problems, spaces
from samabench.runner.experiment import Runner, Summary
from samabench.runner.provenance import collect_provenance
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
    """Reserve the output folder for this run.

    Args:
        out: The folder. It is created if it is missing.

    Raises:
        ConfigurationError: If it already holds the files of a run.
        OutputError: If it cannot be created.
    """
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
    """Run the experiment that a config file describes.

    Args:
        path: The JSON config file.

    Raises:
        SAMAbenchError: If the config is invalid or the run fails.
    """
    conf = load_config(path)
    space = spaces.create(conf.space.name, conf.space.parameters)
    problem = problems.create(conf.problem.name, conf.problem.parameters)
    streams = role_streams(conf.experiment.seed)
    optimizer = optimizers.create(
        conf.optimizer.name,
        conf.optimizer.parameters,
        space=space,
        rng=streams["optimizer"].rng,
        seed=streams["optimizer"].seed,
    )
    out = conf.experiment.output_dir
    _claim_output_folder(out)
    resolved = conf.model_dump(mode="json")
    atomic_json(out / "resolved-config.json", resolved)
    atomic_json(out / "provenance.json", collect_provenance(resolved, streams))
    return Runner(
        conf,
        space,
        problem,
        optimizer,
        EvaluationWriter(out / "evaluations.jsonl"),
        RunWriters(out),
    ).run()
