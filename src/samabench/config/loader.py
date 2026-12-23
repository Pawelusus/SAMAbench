"""Reads a config file."""

from pathlib import Path

from samabench.config.model import AppConfig, parse_config
from samabench.errors import ConfigurationError, IssueCode


def load_config(path: Path) -> AppConfig:
    """Read and validate the JSON config file at ``path``."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, f"cannot read config {path}: {exc}"
        ) from exc
    return parse_config(text)
