"""Appends lines to the JSONL files of a run."""

import json
import os
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path

from samabench.errors import IssueCode, OutputError


class JsonlWriter:
    """Appends rows to one file, each as one line of JSON."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, rows: Iterable[Mapping[str, object]]) -> None:
        """Write ``rows`` in order and flush them.

        All rows are converted first, so nothing is written if one of them fails.
        """
        with self._output_errors("append to"):
            lines = [
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in rows
            ]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.writelines(lines)

    def sync(self) -> None:
        """Force the lines written so far to the disk, so a power cut keeps them."""
        with self._output_errors("sync"), self.path.open("rb+") as handle:
            os.fsync(handle.fileno())

    @contextmanager
    def _output_errors(self, action: str) -> Generator[None]:
        try:
            yield
        except (OSError, TypeError, ValueError) as exc:
            raise OutputError(
                IssueCode.OUTPUT_ERROR, f"failed to {action} {self.path}: {exc}"
            ) from exc
