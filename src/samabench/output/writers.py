"""Writes the output files of a run."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from samabench.core.records import (
    MeasurementRecord,
    PredictionRecord,
    SurrogateUpdateRecord,
)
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
    """

    def __init__(self, output_dir: Path) -> None:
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
