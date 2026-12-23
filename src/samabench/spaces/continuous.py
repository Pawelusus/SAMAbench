"""The continuous search space."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from samabench.errors import ComponentError, IssueCode


def _strict_bound_vector(value: object, label: str) -> tuple[float, ...]:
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
    """A search space with a finite lower and upper bound per dimension."""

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
        """Whether ``candidate`` has the right width and lies within the bounds."""
        return len(candidate) == self.dimension and all(
            not isinstance(x, bool)
            and isinstance(x, (int, float))
            and math.isfinite(x)
            and lo <= x <= hi
            for x, lo, hi in zip(candidate, self.lower, self.upper, strict=True)
        )

    def sample(self, rng: np.random.Generator) -> tuple[float, ...]:
        """Draw one candidate uniformly."""
        return tuple(
            rng.uniform(lo, hi) for lo, hi in zip(self.lower, self.upper, strict=True)
        )


def create_continuous_box(*, lower: object, upper: object) -> ContinuousBox:
    """Build ``continuous_box`` from the bounds in a config."""
    return ContinuousBox(
        _strict_bound_vector(lower, "lower"), _strict_bound_vector(upper, "upper")
    )
