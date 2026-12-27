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

from samabench.core.component_config import ComponentConfig
from samabench.errors import ConfigurationError, IssueCode
from samabench.managed.normalization import Normalization


def _not_blank(value: object) -> object:
    """Refuse text that is empty or holds only spaces.

    Args:
        value: The value from the config. Anything but text passes, because pydantic
            checks the type afterwards.

    Returns:
        The same value.

    Raises:
        ValueError: If the text is blank.
    """
    if isinstance(value, str) and not value.strip():
        raise ValueError("must not be blank")
    return value


def _finite(parameters: dict[str, Any]) -> dict[str, Any]:
    """Refuse parameters that hold NaN or infinity, however deeply nested.

    Args:
        parameters: The component's parameters by name.

    Returns:
        The same parameters.

    Raises:
        ValueError: If a number is not finite.
    """
    # The models' ``allow_inf_nan`` does not reach values of type ``Any``.
    try:
        json.dumps(parameters, allow_nan=False)
    except ValueError:
        raise ValueError("numbers must be finite") from None
    return parameters


class _StrictModel(BaseModel):
    """The rules that all config models share.

    A value of the wrong type is refused instead of converted, and so are unknown keys,
    NaN and infinity. A validated config cannot be changed.
    """

    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


@dataclass(frozen=True, slots=True)
class _CheckedComponentConfig(ComponentConfig):
    """A ``ComponentConfig`` whose values pydantic also checks.

    The checks are here and not in ``ComponentConfig`` because ``core`` does not use
    pydantic.

    Args:
        name: The name the component is registered under, not blank.
        parameters: The component's parameters by name, without NaN or infinity.
    """

    name: Annotated[str, BeforeValidator(_not_blank)]
    parameters: Annotated[dict[str, Any], AfterValidator(_finite)]


class ExperimentConfig(_StrictModel):
    """The settings of the run itself.

    Args:
        name: A name for the experiment.
        seed: The number that all random streams of the run are derived from.
        evaluation_budget: The most objective evaluations the run may make.
        snapshot_interval: Iterations between two snapshots, or ``None`` for none.
        output_dir: The folder for the output files.
    """

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    seed: Annotated[int, Field(ge=0)]
    evaluation_budget: Annotated[int, Field(gt=0)]
    snapshot_interval: Annotated[int, Field(gt=0)] | None
    output_dir: Annotated[Path, BeforeValidator(_not_blank)]


class AppConfig(_StrictModel):
    """One whole config file.

    Args:
        schema_version: The version of the file format.
        experiment: The settings of the run itself.
        problem: The problem to optimize.
        space: The search space to use, or ``None`` for the one the problem supplies.
        initial_design: Chooses the candidates of the first iteration.
        optimizer: Proposes the candidates of all later iterations.
        strategy: Decides which of these candidates are evaluated.
        surrogate: Predicts the fitness of candidates. This and the sections below are
            ``None`` for a run without a surrogate.
        normalization: What is scaled for the surrogate.
        training_strategy: Decides when the surrogate is fitted.
        archive_management: Selects the measurements for each fit.
    """

    # Not ``Literal[2]``: that accepts ``2.0`` even in strict mode.
    schema_version: Annotated[int, Field(ge=2, le=2)]
    experiment: ExperimentConfig
    problem: _CheckedComponentConfig
    space: _CheckedComponentConfig | None = None
    initial_design: _CheckedComponentConfig
    optimizer: _CheckedComponentConfig
    strategy: _CheckedComponentConfig
    surrogate: _CheckedComponentConfig | None = None
    normalization: Normalization | None = None
    training_strategy: _CheckedComponentConfig | None = None
    archive_management: _CheckedComponentConfig | None = None


# A wrong value at one of these places has a code of its own.
_ISSUE_CODES: dict[tuple[int | str, ...], IssueCode] = {
    ("experiment", "seed"): IssueCode.INVALID_SEED,
    ("experiment", "evaluation_budget"): IssueCode.INVALID_EVALUATION_BUDGET,
    ("experiment", "snapshot_interval"): IssueCode.INVALID_SNAPSHOT_INTERVAL,
    ("experiment", "output_dir"): IssueCode.INVALID_OUTPUT_CONFIGURATION,
    ("problem", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("space", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("initial_design", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("optimizer", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("strategy", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("surrogate", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("training_strategy", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
    ("archive_management", "parameters"): IssueCode.INVALID_COMPONENT_PARAMETERS,
}
_KEY_ERRORS = {"missing", "extra_forbidden", "unexpected_keyword_argument"}


def _issue_code(error: ErrorDetails) -> IssueCode:
    """Choose the issue code of a validation error.

    Args:
        error: One entry of the list of errors that pydantic reports.

    Returns:
        The code of the place with the wrong value, or ``INVALID_CONFIGURATION`` for
        any other place and for a missing or unknown key.
    """
    if error["type"] in _KEY_ERRORS:
        return IssueCode.INVALID_CONFIGURATION
    return _ISSUE_CODES.get(error["loc"][:2], IssueCode.INVALID_CONFIGURATION)


def parse_config(text: str) -> AppConfig:
    """Validate the text of a config file.

    Args:
        text: The content of the file, in JSON.

    Raises:
        ConfigurationError: If the text is not a valid config. The first error decides
            the issue code; the message names every error and its place.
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
