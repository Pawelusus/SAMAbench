"""Writes measurements to ``evaluations.jsonl``."""

from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from samabench.core.records import MeasurementRecord
from samabench.output.jsonl import JsonlWriter


class EvaluationWriter:
    """Appends one JSON line per measurement.

    Args:
        path: The file to append to. It is created if it is missing.
    """

    def __init__(self, path: Path) -> None:
        self._lines = JsonlWriter(path)

    def append(self, records: Iterable[MeasurementRecord]) -> None:
        """Append records in order and flush them.

        Args:
            records: The measurements to write.

        Raises:
            OutputError: If they cannot be written.
        """
        self._lines.append(
            {**asdict(record), "candidate": record.candidate.tolist()}
            for record in records
        )

    def sync(self) -> None:
        """Force the lines written so far to the disk, so a power cut keeps them.

        Raises:
            OutputError: If the file is missing or the disk reports an error.
        """
        self._lines.sync()
