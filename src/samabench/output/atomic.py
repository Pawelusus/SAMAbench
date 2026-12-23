"""Writes JSON files that are either complete or absent."""

import contextlib
import json
import os
import tempfile
from pathlib import Path

from samabench.errors import IssueCode, OutputError


def atomic_json(path: Path, payload: object) -> None:
    """Write ``payload`` to a temporary file, then move it to ``path`` in one step."""
    fd: int | None = None
    tmp: str | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = None
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        tmp = None
    except (OSError, TypeError, ValueError) as exc:
        raise OutputError(
            IssueCode.OUTPUT_ERROR, f"failed to write {path}: {exc}"
        ) from exc
    finally:
        if fd is not None:
            os.close(fd)
        if tmp is not None:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
