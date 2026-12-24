"""Writes measurements to ``evaluations.jsonl``."""

import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from samabench.core.records import MeasurementRecord
from samabench.errors import IssueCode, OutputError


class EvaluationWriter:
    """Appends one JSON line per measurement."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, records: Iterable[MeasurementRecord]) -> None:
        """Append ``records`` in order and flush them."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                for record in records:
                    payload = asdict(record)
                    payload["candidate"] = list(record.candidate)
                    handle.write(
                        json.dumps(payload, sort_keys=True, separators=(",", ":"))
                        + "\n"
                    )
                handle.flush()
        except (OSError, TypeError, ValueError) as exc:
            raise OutputError(
                IssueCode.OUTPUT_ERROR, f"failed to append {self.path}: {exc}"
            ) from exc
