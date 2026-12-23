"""Reads a config file."""

import json
from pathlib import Path

from samabench.config.model import AppConfig, parse_config
from samabench.errors import ConfigurationError, IssueCode


def load_config(path: Path) -> AppConfig:
    """Read and validate the JSON config file at ``path``."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, f"cannot load config {path}: {exc}"
        ) from exc
    return parse_config(data)
