"""Writes predictions to ``predictions.jsonl``."""

from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from samabench.core.records import PredictionRecord
from samabench.output.jsonl import JsonlWriter


class PredictionWriter:
    """Appends one JSON line per prediction.

    Args:
        path: The file to append to. It is created if it is missing.
    """

    def __init__(self, path: Path) -> None:
        self._lines = JsonlWriter(path)

    def append(self, records: Iterable[PredictionRecord]) -> None:
        """Append records in order and flush them.

        Args:
            records: The predictions to write.

        Raises:
            OutputError: If they cannot be written.
        """
        self._lines.append(
            {**asdict(record), "candidate": record.candidate.tolist()}
            for record in records
        )
