"""Runs one experiment and writes its output files."""

from dataclasses import dataclass
from pathlib import Path

from samabench.config.model import AppConfig
from samabench.core.run_writer import RunStatus, SurrogateFits
from samabench.errors import (
    ConfigurationError,
    IssueCode,
    OutputError,
    SAMAbenchError,
)
from samabench.managed.managed_algorithm import ManagedAlgorithm
from samabench.output.atomic import atomic_json
from samabench.output.writers import FileRunWriter
from samabench.runner.build import RunComponents
from samabench.runner.preflight import check_components
from samabench.runner.provenance import collect_provenance, complete_provenance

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
_ROLES = (
    "problem",
    "space",
    "initial_design",
    "optimizer",
    "strategy",
    "surrogate",
    "training_strategy",
    "archive_management",
)


@dataclass(frozen=True, slots=True)
class RunSummary:
    """What a completed run reports to its caller.

    Args:
        output_dir: The folder that holds the output files.
        seed: The seed of the experiment.
        completed_iterations: Iterations the run completed.
        objective_evaluations: Objective evaluations it made.
        evaluation_budget: The most objective evaluations it was allowed to make.
        best_evaluation_id: The number of the best measurement.
        best_objective: The objective value of the best measurement.
        best_candidate: The candidate of the best measurement.
        surrogate_fits: The number of surrogate fits, or ``None`` without a surrogate.
    """

    output_dir: str
    seed: int
    completed_iterations: int
    objective_evaluations: int
    evaluation_budget: int
    best_evaluation_id: int
    best_objective: float
    best_candidate: tuple[float, ...]
    surrogate_fits: SurrogateFits | None


class Runner:
    """Runs the managed algorithm and looks after the files of the run.

    Args:
        config: The validated config.
        parts: The components built from it.
    """

    def __init__(self, config: AppConfig, parts: RunComponents) -> None:
        self._config = config
        self._parts = parts

    def run(self) -> RunSummary:
        """Check the components, claim the output folder and run the experiment.

        Raises:
            ConfigurationError: If the components do not fit together or the folder is
                in use. No file is written then.
            SAMAbenchError: If the run fails, after ``failed.json`` is written.
        """
        experiment, parts = self._config.experiment, self._parts
        declarations = check_components(self._config, parts)
        algorithm = ManagedAlgorithm(
            problem=parts.problem,
            space=parts.space,
            initial_design=parts.initial_design,
            optimizer=parts.optimizer,
            strategy=parts.strategy,
            declarations=declarations,
            evaluation_budget=experiment.evaluation_budget,
        )
        out = experiment.output_dir
        writer = FileRunWriter(
            out,
            experiment=self._description(),
            snapshot_interval=experiment.snapshot_interval,
        )
        _claim_output_folder(out)
        try:
            atomic_json(out / "resolved-config.json", parts.resolved_config)
            provenance = collect_provenance(parts.resolved_config, parts.streams)
            atomic_json(out / "provenance.json", provenance)
            stop_reason = algorithm.run(writer)
            complete_provenance(out)
            writer.final(algorithm.status, stop_reason)
        except SAMAbenchError as error:
            _report_failure(error, out, writer, algorithm.status)
            raise
        return self._summary(algorithm.status)

    def _description(self) -> dict[str, object]:
        """Say what the run is about, for its reports.

        Returns:
            Its name and seed, the objective direction, and the name of the component of
            each role, ``None`` for a role that is not used.
        """
        resolved = self._parts.resolved_config
        chosen = {role: resolved.get(role) for role in _ROLES}
        return {
            "name": self._config.experiment.name,
            "seed": self._config.experiment.seed,
            "objective_direction": self._parts.problem.objective_direction,
            **{
                role: None if component is None else component["name"]
                for role, component in chosen.items()
            },
        }

    def _summary(self, status: RunStatus) -> RunSummary:
        """Sum up a completed run.

        Args:
            status: The progress at the end of the run.
        """
        best = status.best
        assert best is not None  # the initial design has at least one candidate
        return RunSummary(
            output_dir=str(self._config.experiment.output_dir),
            seed=self._config.experiment.seed,
            completed_iterations=status.completed_iterations,
            objective_evaluations=status.objective_evaluations,
            evaluation_budget=status.evaluation_budget,
            best_evaluation_id=best.evaluation_id,
            best_objective=best.objective,
            best_candidate=tuple(best.candidate.tolist()),
            surrogate_fits=status.surrogate_fits,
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


def _report_failure(
    error: SAMAbenchError, out: Path, writer: FileRunWriter, status: RunStatus
) -> None:
    """Write the end time and ``failed.json`` of a failed run.

    If that fails too, a note on the error says so.

    Args:
        error: What made the run fail.
        out: The output folder.
        writer: Writes ``failed.json``.
        status: The progress up to the failure.
    """
    try:
        complete_provenance(out)
    except OutputError as secondary:
        error.add_note(f"provenance.json has no end time: {secondary}")
    try:
        writer.failed(error, status)
    except OutputError as secondary:
        error.add_note(f"failed.json was not written: {secondary}")
