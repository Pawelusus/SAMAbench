"""Reads a config from a file or a dictionary."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from samabench.config.model import AppConfig, parse_config
from samabench.errors import ConfigurationError, IssueCode


def load_config(config: Mapping[str, Any] | str | Path) -> AppConfig:
    """Read and validate a config.

    Args:
        config: The path of a JSON file, or its content as a dictionary.

    Raises:
        ConfigurationError: If the file cannot be read, the dictionary holds something
            that JSON has no form for, or the config is not valid.
    """
    if isinstance(config, Mapping):
        return parse_config(_to_json(config))
    try:
        text = Path(config).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, f"cannot read config {config}: {exc}"
        ) from exc
    return parse_config(text)


def _to_json(config: Mapping[str, Any]) -> str:
    """Write a config as JSON text, so that it is checked exactly like a file.

    Args:
        config: The content of a config file.

    Raises:
        ConfigurationError: If a value has no form in JSON.
    """
    try:
        return json.dumps(dict(config))
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, f"cannot write the config as JSON: {exc}"
        ) from exc
