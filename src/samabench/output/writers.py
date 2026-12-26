"""Writes the output files of a run."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from samabench.core.constants import StopReason
from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)
from samabench.core.run_writer import RunStatus
from samabench.errors import OutputError, SAMAbenchError
from samabench.output.atomic import atomic_json
from samabench.output.evaluations import EvaluationWriter
from samabench.output.predictions import PredictionWriter
from samabench.output.surrogate_updates import SurrogateUpdateWriter

EVALUATIONS_FILE = "evaluations.jsonl"
PREDICTIONS_FILE = "predictions.jsonl"
SURROGATE_UPDATES_FILE = "surrogate-updates.jsonl"


class FileRunWriter:
    """Writes everything a run reports into its output folder.

    Every method raises an ``OutputError`` if a file cannot be written.

    Args:
        output_dir: The output folder of the run.
        experiment: What the run is about, for the snapshots and the final result: its
            name and seed, the objective direction and the component of each role.
        snapshot_interval: Iterations between two snapshots, or ``None`` for none.
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        experiment: Mapping[str, object],
        snapshot_interval: int | None,
    ) -> None:
        self._output_dir = output_dir
        self._experiment = experiment
        self._snapshot_interval = snapshot_interval
        self._last_snapshot: str | None = None
        self._evaluations = EvaluationWriter(output_dir / EVALUATIONS_FILE)
        self._predictions = PredictionWriter(output_dir / PREDICTIONS_FILE)
        self._surrogate_updates = SurrogateUpdateWriter(
            output_dir / SURROGATE_UPDATES_FILE
        )

    def measurement(self, record: MeasurementRecord) -> None:
        """Write one measurement at once, so a run that is killed keeps it.

        Args:
            record: The new measurement.
        """
        self._evaluations.append([record])

    def predictions(self, records: Sequence[PredictionRecord]) -> None:
        """Write the predictions of one iteration.

        Args:
            records: The predictions, in the order they were made.
        """
        self._predictions.append(records)

    def surrogate_update(self, record: SurrogateUpdateRecord) -> None:
        """Write one surrogate fit, or one that was due but skipped.

        Args:
            record: What happened in the fit.
        """
        self._surrogate_updates.append([record])

    def iteration_completed(self, status: RunStatus) -> None:
        """Secure the measurements on the disk, and write a snapshot if one is due.

        Args:
            status: The progress of the run, this iteration included.
        """
        self._evaluations.sync()
        completed = status.completed_iterations
        if self._snapshot_interval and completed % self._snapshot_interval == 0:
            name = f"snapshots/snapshot-{completed:06d}.json"
            atomic_json(self._output_dir / name, self._observation("periodic", status))
            self._last_snapshot = name

    def final(self, status: RunStatus, stop_reason: StopReason) -> None:
        """Write ``final.json``, the result of a completed run.

        Args:
            status: The progress at the end of the run.
            stop_reason: Why the run ended.
        """
        self._evaluations.sync()
        report = {**self._observation("final", status), "stop_reason": stop_reason}
        atomic_json(self._output_dir / "final.json", report)

    def failed(self, error: SAMAbenchError, status: RunStatus) -> None:
        """Write ``failed.json``, which says why a run failed.

        If the measurements cannot be forced to the disk, a note on the error says so.

        Args:
            error: What made the run fail.
            status: The progress up to the failure.
        """
        try:
            self._evaluations.sync()
        except OutputError as secondary:
            error.add_note(f"a power cut could lose measurements: {secondary}")
        report = {
            "schema": "samabench.failed-run.v2",
            "kind": "failed",
            "resumable": False,
            "failed_at_utc": _now(),
            "issue_code": error.code,
            "message": str(error),
            "notes": getattr(error, "__notes__", []),
            "experiment_name": self._experiment["name"],
            "completed_iterations": status.completed_iterations,
            "objective_evaluations": status.objective_evaluations,
            "evaluation_budget": status.evaluation_budget,
            "last_completed_snapshot": self._last_snapshot,
            "results_file": EVALUATIONS_FILE,
            **_surrogate_work(status),
        }
        atomic_json(self._output_dir / "failed.json", report)

    def _observation(self, kind: str, status: RunStatus) -> dict[str, object]:
        """Describe the run, for a snapshot or the final result.

        Args:
            kind: Which of the two it is.
            status: The progress of the run.

        Returns:
            The content of the file.
        """
        best = status.best
        has_surrogate = status.surrogate_fits is not None
        return {
            "schema": "samabench.observational-output.v2",
            "kind": kind,
            "resumable": False,
            "timestamp_utc": _now(),
            "experiment": self._experiment,
            "progress": {
                "completed_iterations": status.completed_iterations,
                "objective_evaluations": status.objective_evaluations,
                "evaluation_budget": status.evaluation_budget,
                "best_measured": None
                if best is None
                else {
                    "evaluation_id": best.evaluation_id,
                    "iteration": best.iteration,
                    "candidate": best.candidate.tolist(),
                    "objective": best.objective,
                    "fitness": best.fitness,
                },
            },
            "results_file": EVALUATIONS_FILE,
            "predictions_file": PREDICTIONS_FILE if has_surrogate else None,
            "surrogate_updates_file": SURROGATE_UPDATES_FILE if has_surrogate else None,
            "optimizer_diagnostics": status.optimizer_diagnostics,
            **_surrogate_work(status),
        }


def _surrogate_work(status: RunStatus) -> dict[str, object]:
    """Describe what the surrogate has done so far.

    Args:
        status: The progress of the run.

    Returns:
        Its fits and its working time, each ``None`` without a surrogate.
    """
    fits, seconds = status.surrogate_fits, status.surrogate_seconds
    return {
        "surrogate_fits": None if fits is None else asdict(fits),
        "surrogate_seconds": None if seconds is None else asdict(seconds),
    }


def _now() -> str:
    """The current UTC time in ISO 8601 form."""
    return datetime.now(UTC).isoformat()


class RunWriters:
    """Writes the observational JSON files of one output folder.

    Every method adds ``kind`` and ``resumable`` to the content it is given, and raises
    an ``OutputError`` if the file cannot be written.

    Args:
        output_dir: The output folder of the run.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def snapshot(self, iteration: int, payload: Mapping[str, object]) -> Path:
        """Write a snapshot.

        Args:
            iteration: The last completed iteration; it becomes part of the file name.
            payload: The content of the file.

        Returns:
            The path of the file.
        """
        path = self.output_dir / "snapshots" / f"snapshot-{iteration:06d}.json"
        atomic_json(path, {**payload, "kind": "periodic", "resumable": False})
        return path

    def final(self, payload: Mapping[str, object]) -> Path:
        """Write ``final.json``.

        Args:
            payload: The content of the file.

        Returns:
            The path of the file.
        """
        path = self.output_dir / "final.json"
        atomic_json(path, {**payload, "kind": "final", "resumable": False})
        return path

    def failed(self, payload: Mapping[str, object]) -> Path:
        """Write ``failed.json``.

        Args:
            payload: The content of the file.

        Returns:
            The path of the file.
        """
        path = self.output_dir / "failed.json"
        atomic_json(path, {**payload, "kind": "failed", "resumable": False})
        return path
