"""Writes measurements to ``evaluations.jsonl``."""

from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from samabench.core.records import MeasurementRecord
from samabench.output.jsonl import JsonlWriter


class EvaluationWriter:
    """Appends one JSON line per measurement."""

    def __init__(self, path: Path) -> None:
        self._lines = JsonlWriter(path)

    def append(self, records: Iterable[MeasurementRecord]) -> None:
        """Append ``records`` in order and flush them."""
        self._lines.append(map(asdict, records))
