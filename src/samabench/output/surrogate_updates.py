"""Writes surrogate updates to ``surrogate-updates.jsonl``."""

from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from samabench.core.records import SurrogateUpdateRecord
from samabench.output.jsonl import JsonlWriter


class SurrogateUpdateWriter:
    """Appends one JSON line per surrogate fit, skipped ones included."""

    def __init__(self, path: Path) -> None:
        self._lines = JsonlWriter(path)

    def append(self, records: Iterable[SurrogateUpdateRecord]) -> None:
        """Append ``records`` in order and flush them."""
        self._lines.append(map(asdict, records))
