"""A registry: component factories by name."""

import inspect
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from samabench.errors import ComponentError, IssueCode

T = TypeVar("T")

# Factory keywords that the library supplies itself, so no config may set them.
RESERVED_NAMES = frozenset({"space", "rng", "seed"})


@dataclass(frozen=True, slots=True)
class Registration(Generic[T]):
    """One registered component.

    Args:
        factory: The function that builds it.
        parameter_model: Checks its parameters from a config and adds the defaults.
    """

    factory: Callable[..., T]
    parameter_model: type[BaseModel]


@dataclass
class Registry(Generic[T]):
    """Holds the factories of one role and builds components from them.

    Args:
        unknown_code: The issue code for a name that is not registered.
    """

    unknown_code: IssueCode
    _registrations: dict[str, Registration[T]] = field(default_factory=dict, init=False)

    def register(self, name: str, factory: Callable[..., T]) -> None:
        """Add a component.

        Args:
            name: The name a config uses for it, without spaces around it.
            factory: The function that builds it. Its keywords are the component's
                parameters, and their type annotations decide which values a config may
                give them.

        Raises:
            ValueError: If the name is empty, has spaces around it or is already taken.
            TypeError: If a parameter of the factory has no type annotation.
        """
        if not name or name.strip() != name:
            raise ValueError("component name must be canonical")
        if name in self._registrations:
            raise ValueError(f"duplicate component name: {name}")
        self._registrations[name] = Registration(factory, _parameter_model(factory))

    def registration(self, name: str) -> Registration[T]:
        """Look up a registered component without building it.

        Args:
            name: The name it is registered under.

        Raises:
            ComponentError: If the name is unknown.
        """
        if name not in self._registrations:
            raise ComponentError(
                self.unknown_code,
                f"unknown component {name!r}; available={self.names()}",
            )
        return self._registrations[name]

    def resolve(self, name: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        """Check the parameters of a component and add the defaults left out.

        Args:
            name: The name the component is registered under.
            parameters: Its parameters from the config, by name.

        Returns:
            All parameters of the component by name, in the types its factory declares.

        Raises:
            ComponentError: If the name is unknown, or a parameter is unknown, missing
                or of the wrong type.
        """
        model = self.registration(name).parameter_model
        if clashes := sorted(RESERVED_NAMES & parameters.keys()):
            raise _invalid_parameters(name, f"a config cannot set {', '.join(clashes)}")
        try:
            # Only JSON text, not a mapping, lets strict mode read enums.
            return dict(model.model_validate_json(json.dumps(dict(parameters))))
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in exc.errors(include_url=False)
            )
            raise _invalid_parameters(name, details) from exc
        except (TypeError, ValueError) as exc:  # not possible in JSON
            raise _invalid_parameters(name, exc) from exc

    def create(self, name: str, parameters: Mapping[str, Any], **reserved: Any) -> T:
        """Build a registered component.

        Args:
            name: The name it is registered under.
            parameters: Its parameters from the config, by name.
            **reserved: What the library supplies itself, for example ``rng``. The
                factory receives only those it declares.

        Raises:
            ComponentError: If the name is unknown, or the parameters are invalid.
        """
        resolved = self.resolve(name, parameters)
        factory = self.registration(name).factory
        declared = inspect.signature(factory).parameters
        supplied = {key: reserved[key] for key in reserved if key in declared}
        try:
            return factory(**resolved, **supplied)
        except (TypeError, ValueError) as exc:
            raise _invalid_parameters(name, exc) from exc

    def names(self) -> tuple[str, ...]:
        """The registered names, sorted."""
        return tuple(sorted(self._registrations))


def _parameter_model(factory: Callable[..., object]) -> type[BaseModel]:
    """Build the pydantic model that checks the parameters of a factory.

    It converts no value to another type, and refuses unknown names, NaN and infinity.

    Args:
        factory: The function whose keywords become the fields of the model, except
            those that the library supplies.

    Raises:
        TypeError: If a keyword has no type annotation.
    """
    fields: dict[str, Any] = {}
    for name, parameter in inspect.signature(factory, eval_str=True).parameters.items():
        if name in RESERVED_NAMES:
            continue
        if parameter.annotation is parameter.empty:
            raise TypeError(f"parameter {name!r} of a factory needs a type annotation")
        required = parameter.default is parameter.empty
        fields[name] = (parameter.annotation, ... if required else parameter.default)
    rules = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    model: type[BaseModel] = create_model("Parameters", __config__=rules, **fields)
    return model


def _invalid_parameters(name: str, problem: object) -> ComponentError:
    """Build the error for parameters a component cannot be built with.

    Args:
        name: The registered name of the component.
        problem: What is wrong with the parameters.
    """
    return ComponentError(
        IssueCode.INVALID_COMPONENT_PARAMETERS,
        f"invalid parameters for {name}: {problem}",
    )
