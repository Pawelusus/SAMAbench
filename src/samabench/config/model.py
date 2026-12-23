"""The validated form of a config file, and the checks that produce it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from samabench.errors import ConfigurationError, IssueCode


def _int(
    value: object, name: str, *, positive: bool = False, nonnegative: bool = False
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        codes = {
            "seed": IssueCode.INVALID_SEED,
            "iterations": IssueCode.INVALID_ITERATION_COUNT,
            "snapshot_interval": IssueCode.INVALID_SNAPSHOT_INTERVAL,
        }
        raise ConfigurationError(
            codes.get(name, IssueCode.INVALID_CONFIGURATION),
            f"{name} must be an integer and not a Boolean",
        )
    if positive and value <= 0:
        raise ConfigurationError(
            IssueCode.INVALID_ITERATION_COUNT, f"{name} must be positive"
        )
    if nonnegative and value < 0:
        raise ConfigurationError(
            IssueCode.INVALID_SNAPSHOT_INTERVAL, f"{name} must be non-negative"
        )
    return value


@dataclass(frozen=True, slots=True)
class ComponentConfig:
    """The registered name of one component and its parameters."""

    name: str
    parameters: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """The settings of the run itself."""

    name: str
    seed: int
    iterations: int
    snapshot_interval: int | None
    output_dir: Path


@dataclass(frozen=True, slots=True)
class AppConfig:
    """One whole config file."""

    schema_version: int
    experiment: ExperimentConfig
    space: ComponentConfig
    problem: ComponentConfig
    optimizer: ComponentConfig


def _object(
    value: object, label: str, allowed: set[str], required: set[str]
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, f"{label} must be an object"
        )
    unknown = set(value) - allowed
    missing = required - set(value)
    if unknown:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION,
            f"unknown {label} fields: {sorted(unknown)}",
        )
    if missing:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION,
            f"missing {label} fields: {sorted(missing)}",
        )
    return value


def _component(value: object, label: str) -> ComponentConfig:
    obj = _object(value, label, {"name", "parameters"}, {"name", "parameters"})
    if not isinstance(obj["name"], str) or not obj["name"].strip():
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, f"{label}.name must be non-empty"
        )
    if not isinstance(obj["parameters"], dict):
        raise ConfigurationError(
            IssueCode.INVALID_COMPONENT_PARAMETERS,
            f"{label}.parameters must be an object",
        )
    return ComponentConfig(obj["name"], dict(obj["parameters"]))


def parse_config(data: object) -> AppConfig:
    """Validate decoded JSON and return it as an ``AppConfig``."""
    root = _object(
        data,
        "root",
        {"schema_version", "experiment", "space", "problem", "optimizer"},
        {"schema_version", "experiment", "space", "problem", "optimizer"},
    )
    if root["schema_version"] != 1:
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, "schema_version must be 1"
        )
    exp = _object(
        root["experiment"],
        "experiment",
        {"name", "seed", "iterations", "snapshot_interval", "output_dir"},
        {"name", "seed", "iterations", "snapshot_interval", "output_dir"},
    )
    if not isinstance(exp["name"], str) or not exp["name"].strip():
        raise ConfigurationError(
            IssueCode.INVALID_CONFIGURATION, "experiment.name must be non-empty"
        )
    seed = _int(exp["seed"], "seed")
    iterations = _int(exp["iterations"], "iterations", positive=True)
    interval = exp["snapshot_interval"]
    if interval is not None:
        interval = _int(interval, "snapshot_interval", nonnegative=True)
        if interval == 0:
            interval = None
    if not isinstance(exp["output_dir"], str) or not exp["output_dir"].strip():
        raise ConfigurationError(
            IssueCode.INVALID_OUTPUT_CONFIGURATION, "output_dir must be non-empty"
        )
    return AppConfig(
        1,
        ExperimentConfig(
            exp["name"].strip(), seed, iterations, interval, Path(exp["output_dir"])
        ),
        _component(root["space"], "space"),
        _component(root["problem"], "problem"),
        _component(root["optimizer"], "optimizer"),
    )
