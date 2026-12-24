"""Writes predictions to ``predictions.jsonl``."""

from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from samabench.core.records import PredictionRecord
from samabench.output.jsonl import JsonlWriter


class PredictionWriter:
    """Appends one JSON line per prediction."""

    def __init__(self, path: Path) -> None:
        self._lines = JsonlWriter(path)

    def append(self, records: Iterable[PredictionRecord]) -> None:
        """Append ``records`` in order and flush them."""
        self._lines.append(map(asdict, records))
