"""Records the conditions of a run, so that two runs can be compared."""

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from threadpoolctl import threadpool_info

from samabench.errors import IssueCode, OutputError
from samabench.output.atomic import atomic_json
from samabench.runner.seeding import RoleStream

# The only environment variables that are read; any other could hold a secret.
THREAD_SETTINGS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def collect_provenance(
    resolved_config: Mapping[str, object], streams: Mapping[str, RoleStream]
) -> dict[str, object]:
    """Describe a run that is about to start; its end time is still ``None``."""
    experiment = resolved_config["experiment"]
    assert isinstance(experiment, dict)
    return {
        "schema": "samabench.provenance.v1",
        "kind": "provenance",
        "experiment": {
            "config_sha256": _config_hash(resolved_config),
            "seed": experiment["seed"],
            "streams": {
                role: {"spawn_key": list(stream.spawn_key), "seed": stream.seed}
                for role, stream in streams.items()
            },
            "source": _source_state(),
            "started_utc": _now(),
            "ended_utc": None,
        },
        "software": {
            "python": {
                "version": platform.python_version(),
                "implementation": platform.python_implementation(),
            },
            "packages": _installed_packages(),
        },
        "surrogate": None,
        "hardware": {
            "os": platform.system(),
            "kernel": platform.release(),
            "cpu_model": _cpu_model(),
            "cpu_count": os.cpu_count(),
            "gpu": None,
        },
        "threads": {
            **{name: os.environ.get(name) for name in THREAD_SETTINGS},
            "blas": threadpool_info(),
        },
    }


def complete_provenance(output_dir: Path) -> None:
    """Add the end time to the ``provenance.json`` of a run that has ended."""
    path = output_dir / "provenance.json"
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        content["experiment"]["ended_utc"] = _now()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise OutputError(
            IssueCode.OUTPUT_ERROR, f"cannot complete {path}: {exc}"
        ) from exc
    atomic_json(path, content)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _config_hash(resolved_config: Mapping[str, object]) -> str:
    canonical = json.dumps(
        resolved_config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _installed_packages() -> dict[str, str]:
    packages: dict[str, str] = {}
    for distribution in metadata.distributions():
        # The first one found is the one Python imports.
        packages.setdefault(distribution.metadata["Name"], distribution.version)
    return dict(sorted(packages.items()))


def _source_state() -> dict[str, object]:
    package = Path(__file__).parents[1]

    def git(*arguments: str) -> str:
        command = ["git", "--no-optional-locks", "-C", str(package), *arguments]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        return result.stdout.strip()

    try:
        # Fails for a copy that is only installed inside some other repository.
        git("ls-files", "--error-unmatch", "__init__.py")
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(git("status", "--porcelain", "--", ".")),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "uncommitted_changes": None}


def _cpu_model() -> str | None:
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if line.startswith("model name"):
            return line.partition(":")[2].strip()
    return platform.processor() or None
