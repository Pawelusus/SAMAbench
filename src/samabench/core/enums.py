"""Closed sets of values that several modules share."""

from enum import StrEnum


class ObjectiveDirection(StrEnum):
    """Whether a problem's best objective value is its lowest or its highest."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


class SurrogateUpdateMode(StrEnum):
    """What an update did to the surrogate.

    ``SKIPPED`` means that the surrogate could not use the selected rows, so the
    previous model stayed in use.
    """

    INITIAL_FIT = "initial_fit"
    REFIT = "refit"
    CONTEXT_INSTALL = "context_install"
    CONTEXT_REPLACE = "context_replace"
    SKIPPED = "skipped"


class SurrogateUpdateReason(StrEnum):
    """Why an update of the surrogate was due."""

    INITIALIZATION = "initialization"
    EVERY_ITERATION = "every_iteration"
    PERIODIC = "periodic"
