"""Closed sets of values that several modules share."""

from enum import StrEnum


class ObjectiveDirection(StrEnum):
    """Whether a problem's best objective value is its lowest or its highest."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


class TellRule(StrEnum):
    """Which candidates of a generation the optimizer is told about.

    ``ALL_ROWS`` tells every candidate, with predicted fitness where it was not
    measured. ``EVALUATED_ONLY`` tells only the measured ones.
    """

    ALL_ROWS = "all_rows"
    EVALUATED_ONLY = "evaluated_only"


class StopReason(StrEnum):
    """Why a run ended normally.

    ``BUDGET`` means that the next iteration would not fit into the budget.
    """

    BUDGET = "budget"


class SurrogateUpdateMode(StrEnum):
    """What an update did to the surrogate.

    ``INITIAL_FIT`` and ``REFIT`` train a model. ``CONTEXT_INSTALL`` and
    ``CONTEXT_REPLACE`` are the same for a surrogate that learns in context, which
    stores the measurements instead of training on them.
    ``SKIPPED`` means that the surrogate could not use the selected rows, so the
    previous model stayed in use.
    """

    INITIAL_FIT = "initial_fit"
    REFIT = "refit"
    CONTEXT_INSTALL = "context_install"
    CONTEXT_REPLACE = "context_replace"
    SKIPPED = "skipped"


class SurrogateUpdateReason(StrEnum):
    """Why an update of the surrogate was due.

    ``INITIALIZATION`` is the first fit. ``EVERY_ITERATION`` and ``PERIODIC`` name the
    rule that asked for a later one.
    """

    INITIALIZATION = "initialization"
    EVERY_ITERATION = "every_iteration"
    PERIODIC = "periodic"


class FeatureNormalization(StrEnum):
    """How candidates are described to the surrogate.

    ``IDENTITY`` leaves them as they are. ``UNIT_CUBE`` uses the features of the search
    space, where every variable of a continuous space ranges from 0 to 1.
    """

    IDENTITY = "identity"
    UNIT_CUBE = "unit_cube"


class TargetNormalization(StrEnum):
    """How fitness values are scaled for the surrogate.

    ``IDENTITY`` leaves them as they are. ``STANDARD`` subtracts the mean and divides by
    the standard deviation.
    """

    IDENTITY = "identity"
    STANDARD = "standard"
