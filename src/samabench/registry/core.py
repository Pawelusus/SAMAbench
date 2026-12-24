"""A registry: component factories by name."""

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from samabench.errors import ComponentError, IssueCode

T = TypeVar("T")

# Factory keywords that the library supplies itself, so no config may set them.
RESERVED_NAMES = frozenset({"space", "rng", "seed"})


@dataclass
class Registry(Generic[T]):
    """Holds the factories of one role and builds components from them.

    Args:
        unknown_code: The issue code for a name that is not registered.
        _factories: The factories by name. ``register`` fills this dictionary.
    """

    unknown_code: IssueCode
    _factories: dict[str, Callable[..., T]] = field(default_factory=dict)

    def register(self, name: str, factory: Callable[..., T]) -> None:
        """Add a component.

        Args:
            name: The name a config uses for it, without spaces around it.
            factory: The function or class that builds it from its parameters.

        Raises:
            ValueError: If the name is empty, has spaces around it or is already taken.
        """
        if not name or name.strip() != name:
            raise ValueError("component name must be canonical")
        if name in self._factories:
            raise ValueError(f"duplicate component name: {name}")
        self._factories[name] = factory

    def create(self, name: str, parameters: Mapping[str, Any], **reserved: Any) -> T:
        """Build a registered component.

        Args:
            name: The name it is registered under.
            parameters: Its parameters from the config, by name.
            **reserved: What the library supplies itself, for example ``rng``. The
                factory receives only those it declares.

        Raises:
            ComponentError: If the name is unknown, or the factory refuses the
                parameters.
        """
        if name not in self._factories:
            raise ComponentError(
                self.unknown_code,
                f"unknown component {name!r}; available={self.names()}",
            )
        if clashes := sorted(RESERVED_NAMES & parameters.keys()):
            raise ComponentError(
                IssueCode.INVALID_COMPONENT_PARAMETERS,
                f"{name}: a config cannot set {', '.join(clashes)}",
            )
        factory = self._factories[name]
        declared = inspect.signature(factory).parameters
        supplied = {key: reserved[key] for key in reserved if key in declared}
        try:
            return factory(**parameters, **supplied)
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
