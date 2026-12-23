"""The models a config file is validated with, and the issue codes of its errors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
)
from pydantic_core import ErrorDetails

from samabench.errors import ConfigurationError, IssueCode


def _not_blank(value: object) -> object:
    if isinstance(value, str) and not value.strip():
        raise ValueError("must not be blank")
    return value


def _finite(parameters: dict[str, Any]) -> dict[str, Any]:
    # The models' ``allow_inf_nan`` does not reach values of type ``Any``.
    try:
        json.dumps(parameters, allow_nan=False)
    except ValueError:
        raise ValueError("numbers must be finite") from None
    return parameters


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


@dataclass(frozen=True, slots=True)
class ComponentConfig:
    """The registered name of one component and its parameters."""

    name: Annotated[str, BeforeValidator(_not_blank)]
    parameters: Annotated[dict[str, Any], AfterValidator(_finite)]


class ExperimentConfig(_StrictModel):
    """The settings of the run itself."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    seed: Annotated[int, Field(ge=0)]
    iterations: Annotated[int, Field(gt=0)]
    snapshot_interval: Annotated[int, Field(gt=0)] | None
    output_dir: Annotated[Path, BeforeValidator(_not_blank)]


class AppConfig(_StrictModel):
    """One whole config file."""

    # Not ``Literal[1]``: that accepts ``true`` and ``1.0`` even in strict mode.
    schema_version: Annotated[int, Field(ge=1, le=1)]
    experiment: ExperimentConfig
    space: ComponentConfig
    problem: ComponentConfig
    optimizer: ComponentConfig


# A wrong value at one of these places has a code of its own.
_ISSUE_CODES: dict[tuple[int | str, ...], IssueCode] = {
    ("experiment", "seed"): IssueCode.INVALID_SEED,
    ("experiment", "iterations"): IssueCode.INVALID_ITERATION_COUNT,
    ("experiment", "snapshot_interval"): IssueCode.INVALID_SNAPSHOT_INTERVAL,
    ("experiment", "output_dir"): IssueCode.INVALID_OUTPUT_CONFIGURATION,
    ("space", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("problem", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("optimizer", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
}
_KEY_ERRORS = {"missing", "extra_forbidden", "unexpected_keyword_argument"}


def _issue_code(error: ErrorDetails) -> IssueCode:
    if error["type"] in _KEY_ERRORS:
        return IssueCode.INVALID_CONFIGURATION
    return _ISSUE_CODES.get(error["loc"][:2], IssueCode.INVALID_CONFIGURATION)


def parse_config(text: str) -> AppConfig:
    """Validate the JSON text of a config file.

    The first error decides the issue code; the message names every error and its place.
    """
    try:
        # Only JSON text, not a decoded mapping, lets strict mode read paths and enums.
        return AppConfig.model_validate_json(text)
    except ValidationError as exc:
        errors = exc.errors(include_url=False)
        details = "; ".join(
            f"{'.'.join(map(str, error['loc'])) or 'config'}: {error['msg']}"
            for error in errors
        )
        raise ConfigurationError(_issue_code(errors[0]), details) from exc
