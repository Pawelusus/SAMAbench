"""Issue codes and the errors that carry them."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from enum import StrEnum


class IssueCode(StrEnum):
    """Stable codes that name the kind of a failure."""

    INVALID_CONFIGURATION = "INVALID_CONFIGURATION"
    INVALID_EVALUATION_BUDGET = "INVALID_EVALUATION_BUDGET"
    INVALID_SEED = "INVALID_SEED"
    INVALID_SNAPSHOT_INTERVAL = "INVALID_SNAPSHOT_INTERVAL"
    INVALID_OUTPUT_CONFIGURATION = "INVALID_OUTPUT_CONFIGURATION"
    INVALID_SEARCH_SPACE = "INVALID_SEARCH_SPACE"
    UNKNOWN_SPACE = "UNKNOWN_SPACE"
    UNKNOWN_PROBLEM = "UNKNOWN_PROBLEM"
    UNKNOWN_INITIAL_DESIGN = "UNKNOWN_INITIAL_DESIGN"
    UNKNOWN_OPTIMIZER = "UNKNOWN_OPTIMIZER"
    UNKNOWN_STRATEGY = "UNKNOWN_STRATEGY"
    UNKNOWN_SURROGATE = "UNKNOWN_SURROGATE"
    UNKNOWN_TRAINING_STRATEGY = "UNKNOWN_TRAINING_STRATEGY"
    UNKNOWN_ARCHIVE_MANAGEMENT = "UNKNOWN_ARCHIVE_MANAGEMENT"
    INVALID_COMPONENT_PARAMETERS = "INVALID_COMPONENT_PARAMETERS"
    INCOMPATIBLE_COMPONENTS = "INCOMPATIBLE_COMPONENTS"
    MISSING_OPTIONAL_DEPENDENCY = "MISSING_OPTIONAL_DEPENDENCY"
    OBJECTIVE_ERROR = "OBJECTIVE_ERROR"
    COMPONENT_ERROR = "COMPONENT_ERROR"
    OUTPUT_ERROR = "OUTPUT_ERROR"
    INVALID_COMPARISON = "INVALID_COMPARISON"
    INTERNAL_CONTRACT_ERROR = "INTERNAL_CONTRACT_ERROR"


class SAMAbenchError(Exception):
    """Base class of every error SAMAbench raises on purpose.

    Args:
        code: The kind of the failure.
        message: What went wrong, for the user.
    """

    def __init__(self, code: IssueCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class ConfigurationError(SAMAbenchError):
    """The config file is invalid."""


class ComponentError(SAMAbenchError):
    """A component is unknown, cannot be built, or raised during a run."""


class ContractError(SAMAbenchError):
    """A component returned something its contract forbids."""


class ObjectiveError(SAMAbenchError):
    """An objective evaluation failed or broke its contract."""


class OutputError(SAMAbenchError):
    """An output file could not be written."""


class ComparisonError(SAMAbenchError):
    """Finished runs cannot be compared in the way that was asked for.

    Args:
        message: What is wrong, for the user.
    """

    def __init__(self, message: str) -> None:
        super().__init__(IssueCode.INVALID_COMPARISON, message)


@contextmanager
def component_errors(source: str) -> Generator[None]:
    """Report any exception in the ``with`` block as a ``ComponentError``.

    Args:
        source: Which component the block calls, for the error message.
    """
    try:
        yield
    except Exception as exc:
        raise ComponentError(
            IssueCode.COMPONENT_ERROR, f"{source} raised {type(exc).__name__}: {exc}"
        ) from exc
