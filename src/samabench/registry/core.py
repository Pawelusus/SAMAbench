"""A registry: component factories by name."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from samabench.errors import ComponentError, IssueCode

T = TypeVar("T")


@dataclass
class Registry(Generic[T]):
    """Holds the factories of one role and builds components from them."""

    unknown_code: IssueCode
    _factories: dict[str, Callable[..., T]] = field(default_factory=dict)

    def register(self, name: str, factory: Callable[..., T]) -> None:
        """Add ``factory`` under ``name``, which must be new."""
        if not name or name.strip() != name:
            raise ValueError("component name must be canonical")
        if name in self._factories:
            raise ValueError(f"duplicate component name: {name}")
        self._factories[name] = factory

    def create(self, name: str, **parameters: Any) -> T:
        """Build the component registered as ``name``."""
        if name not in self._factories:
            raise ComponentError(
                self.unknown_code,
                f"unknown component {name!r}; available={self.names()}",
            )
        try:
            return self._factories[name](**parameters)
        except ComponentError:
            raise
        except (TypeError, ValueError) as exc:
            raise ComponentError(
                IssueCode.INVALID_COMPONENT_PARAMETERS,
                f"invalid parameters for {name}: {exc}",
            ) from exc

    def names(self) -> tuple[str, ...]:
        """The registered names, sorted."""
        return tuple(sorted(self._factories))
