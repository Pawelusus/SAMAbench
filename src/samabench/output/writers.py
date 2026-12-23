"""Writes the snapshots and the last file of a run."""

from collections.abc import Mapping
from pathlib import Path

from samabench.output.atomic import atomic_json


class RunWriters:
    """Writes the observational JSON files of one output folder."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def snapshot(self, iteration: int, payload: Mapping[str, object]) -> Path:
        """Write the snapshot of ``iteration`` and return its path."""
        path = self.output_dir / "snapshots" / f"snapshot-{iteration:06d}.json"
        atomic_json(path, {**payload, "kind": "periodic", "resumable": False})
        return path

    def final(self, payload: Mapping[str, object]) -> Path:
        """Write ``final.json`` and return its path."""
        path = self.output_dir / "final.json"
        atomic_json(path, {**payload, "kind": "final", "resumable": False})
        return path

    def failed(self, payload: Mapping[str, object]) -> Path:
        """Write ``failed.json`` and return its path."""
        path = self.output_dir / "failed.json"
        atomic_json(path, {**payload, "kind": "failed", "resumable": False})
        return path
