"""Writes surrogate updates to ``surrogate-updates.jsonl``."""

from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from samabench.core.records import SurrogateUpdateRecord
from samabench.output.jsonl import JsonlWriter


class SurrogateUpdateWriter:
    """Appends one JSON line per surrogate fit, skipped ones included.

    Args:
        path: The file to append to. It is created if it is missing.
    """

    def __init__(self, path: Path) -> None:
        self._lines = JsonlWriter(path)

    def append(self, records: Iterable[SurrogateUpdateRecord]) -> None:
        """Append records in order and flush them.

        Args:
            records: The surrogate updates to write.

        Raises:
            OutputError: If they cannot be written.
        """
        self._lines.append(map(asdict, records))
