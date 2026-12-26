"""A registry: the components of one role, found in the package of that role."""

import importlib
import inspect
import json
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Generic, ParamSpec, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from samabench.errors import ComponentError, IssueCode

T = TypeVar("T")
P = ParamSpec("P")

# Factory keywords that the library supplies itself, so no config may set them.
RESERVED_NAMES = frozenset({"space", "rng", "seed"})


@dataclass(frozen=True, slots=True)
class Registration(Generic[T]):
    """One registered component.

    Args:
        factory: The function that builds it.
        parameter_model: Checks its parameters from a config and adds the defaults.
        example: Parameters that a test can build it with.
        extra: The optional extra of SAMAbench it needs, or ``None``.
    """

    factory: Callable[..., T]
    parameter_model: type[BaseModel]
    example: Mapping[str, Any]
    extra: str | None


@dataclass
class Registry(Generic[T]):
    """Finds the components of one role and builds them.

    Every module of the role's package registers its own component with ``register``.
    The registry imports these modules when it is first asked for a component, and not
    before, so that importing SAMAbench stays fast.

    Args:
        package: The full name of the package that holds the components.
        unknown_code: The issue code for a name that is not registered.
    """

    package: str
    unknown_code: IssueCode
    _registrations: dict[str, Registration[T]] = field(default_factory=dict, init=False)
    _discovered: bool = field(default=False, init=False)

    def register(
        self, name: str, *, example: Mapping[str, Any], extra: str | None = None
    ) -> Callable[[Callable[P, T]], Callable[P, T]]:
        """Register the function below as the factory of a component.

        The keywords of that function are the component's parameters, and their type
        annotations decide which values a config may give them.

        Args:
            name: The name a config uses for the component, without spaces around it.
            example: Parameters that a test can build it with.
            extra: The optional extra of SAMAbench it needs, or ``None``.

        Returns:
            A decorator that leaves the function unchanged. It raises a
            ``ComponentError`` if the name is already taken, and a ``TypeError`` if a
            parameter has no type annotation.

        Raises:
            ValueError: If the name is empty or has spaces around it.
        """
        if not name or name.strip() != name:
            raise ValueError("component name must be canonical")

        def add(factory: Callable[P, T]) -> Callable[P, T]:
            """Register a factory under the name given to ``register``.

            Args:
                factory: The function below the decorator.

            Returns:
                The same function.
            """
            if name in self._registrations:
                other = self._registrations[name].factory.__module__
                raise ComponentError(
                    IssueCode.COMPONENT_ERROR,
                    f"two components are named {name!r}, in {other} and in "
                    f"{factory.__module__}",
                )
            model = _parameter_model(factory)
            self._registrations[name] = Registration(factory, model, example, extra)
            return factory

        return add

    def registration(self, name: str) -> Registration[T]:
        """Look up a registered component without building it.

        Args:
            name: The name it is registered under.

        Raises:
            ComponentError: If the name is unknown, or the components cannot be found.
        """
        self._discover()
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
            ComponentError: If the name is unknown, the parameters are invalid, or a
                package the component needs is not installed.
        """
        resolved = self.resolve(name, parameters)
        registration = self.registration(name)
        factory = registration.factory
        declared = inspect.signature(factory).parameters
        supplied = {key: reserved[key] for key in reserved if key in declared}
        try:
            return factory(**resolved, **supplied)
        except ImportError as exc:
            extra = registration.extra
            advice = f"; install samabench[{extra}]" if extra else ""
            raise ComponentError(
                IssueCode.MISSING_OPTIONAL_DEPENDENCY,
                f"{name} needs a package that cannot be imported: {exc}{advice}",
            ) from exc
        except (TypeError, ValueError) as exc:
            raise _invalid_parameters(name, exc) from exc

    def names(self) -> tuple[str, ...]:
        """List the registered names, sorted.

        Raises:
            ComponentError: If the components cannot be found.
        """
        self._discover()
        return tuple(sorted(self._registrations))

    def _discover(self) -> None:
        """Import every module of the package, unless that is already done.

        Raises:
            ComponentError: If a module cannot be imported, or two components have the
                same name.
        """
        if self._discovered:
            return
        path = importlib.import_module(self.package).__path__
        for module in sorted(info.name for info in pkgutil.iter_modules(path)):
            full_name = f"{self.package}.{module}"
            try:
                importlib.import_module(full_name)
            except Exception as exc:
                raise ComponentError(
                    IssueCode.COMPONENT_ERROR,
                    f"cannot import {full_name}: {type(exc).__name__}: {exc}",
                ) from exc
        self._discovered = True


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
