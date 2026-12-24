"""Writes the snapshots and the last file of a run."""

from collections.abc import Mapping
from pathlib import Path

from samabench.output.atomic import atomic_json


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
