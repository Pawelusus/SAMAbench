"""The continuous search space."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import spaces


def _strict_bound_vector(value: object, label: str) -> tuple[float, ...]:
    """Check one list of bounds and turn it into a tuple.

    Args:
        value: The bounds from the config, one per variable.
        label: ``lower`` or ``upper``, for the error message.

    Raises:
        ComponentError: If the list is empty or holds anything but finite numbers.
    """
    if not isinstance(value, (list, tuple)) or not value:
        raise ComponentError(
            IssueCode.INVALID_SEARCH_SPACE, f"{label} must be a non-empty array"
        )
    converted: list[float] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ComponentError(
                IssueCode.INVALID_SEARCH_SPACE,
                f"{label}[{index}] must be a JSON number and not a Boolean or string",
            )
        number = float(item)
        if not math.isfinite(number):
            raise ComponentError(
                IssueCode.INVALID_SEARCH_SPACE, f"{label}[{index}] must be finite"
            )
        converted.append(number)
    return tuple(converted)


@dataclass(frozen=True, slots=True)
class ContinuousBox:
    """A search space with a finite lower and upper bound per variable.

    Args:
        lower: The lowest value of each variable.
        upper: The highest value of each variable, above its lowest.
        identity: The registered name.

    Raises:
        ComponentError: If a bound is not a finite number, or the bounds do not fit
            together.
    """

    lower: tuple[float, ...]
    upper: tuple[float, ...]
    identity: str = "continuous_box"

    def __post_init__(self) -> None:
        if not self.lower or len(self.lower) != len(self.upper):
            raise ComponentError(
                IssueCode.INVALID_SEARCH_SPACE,
                "continuous bounds must be non-empty and aligned",
            )
        if any(
            isinstance(x, bool)
            or not isinstance(x, (int, float))
            or not math.isfinite(x)
            for x in self.lower + self.upper
        ):
            raise ComponentError(
                IssueCode.INVALID_SEARCH_SPACE,
                "continuous bounds must contain finite numbers only",
            )
        if any(a >= b for a, b in zip(self.lower, self.upper, strict=True)):
            raise ComponentError(
                IssueCode.INVALID_SEARCH_SPACE,
                "every lower bound must be less than its upper bound",
            )

    @property
    def dimension(self) -> int:
        """The number of variables."""
        return len(self.lower)

    def contains(self, candidate: Sequence[object]) -> bool:
        """Tell whether a candidate lies within the bounds.

        Args:
            candidate: One value per variable. With a wrong number of values, or one
                that is not a finite number, it lies outside.
        """
        return len(candidate) == self.dimension and all(
            not isinstance(x, bool)
            and isinstance(x, (int, float))
            and math.isfinite(x)
            and lo <= x <= hi
            for x, lo, hi in zip(candidate, self.lower, self.upper, strict=True)
        )

    def sample(self, rng: np.random.Generator) -> tuple[float, ...]:
        """Draw one candidate uniformly.

        Args:
            rng: The source of random numbers.
        """
        return tuple(
            rng.uniform(lo, hi) for lo, hi in zip(self.lower, self.upper, strict=True)
        )


@spaces.register("continuous_box", example={"lower": [-1.0], "upper": [1.0]})
def create_continuous_box(*, lower: list[float], upper: list[float]) -> ContinuousBox:
    """Build ``continuous_box`` from the bounds in a config.

    Args:
        lower: The lowest value of each variable.
        upper: The highest value of each variable, above its lowest.

    Raises:
        ComponentError: If the bounds are invalid.
    """
    return ContinuousBox(
        _strict_bound_vector(lower, "lower"), _strict_bound_vector(upper, "upper")
    )
