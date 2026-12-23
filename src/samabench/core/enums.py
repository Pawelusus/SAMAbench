"""Closed sets of values that several modules share."""

from enum import StrEnum


class ObjectiveDirection(StrEnum):
    """Whether a problem's best objective value is its lowest or its highest."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"
