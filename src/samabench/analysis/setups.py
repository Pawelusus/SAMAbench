"""Says which problem and which setup a run had."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from samabench.config.model import AppConfig
from samabench.core.component_config import ComponentConfig


@dataclass(frozen=True, slots=True)
class Component:
    """One component of a run, with everything that decides how it worked.

    Two components are equal if their names and all their parameters are.

    Args:
        name: The name that a config uses for it, or ``none`` if the run had no such
            component.
        parameters: Its parameters by name. A name with a dot, such as ``space.lower``,
            says that the value comes from another section of the config or from
            ``provenance.json``.
    """

    name: str
    parameters: Mapping[str, Any]

    def __hash__(self) -> int:
        """Calculate a hash from the names alone, because a list has none."""
        return hash((self.name, frozenset(self.parameters)))


@dataclass(frozen=True, slots=True)
class Setup:
    """Everything that a run chose about the algorithm.

    Two setups are equal if all their parts are. The parts are in the order in which
    tables show them.

    Args:
        surrogate: The surrogate, what is scaled for it, and the exact model.
        strategy: Decides which candidates are evaluated.
        archive_management: Selects the measurements for each fit.
        optimizer: Proposes candidates.
        training_strategy: Decides when the surrogate is fitted.
        initial_design: Chooses the candidates of the first iteration.
    """

    surrogate: Component
    strategy: Component
    archive_management: Component
    optimizer: Component
    training_strategy: Component
    initial_design: Component


PARTS = tuple(part.name for part in fields(Setup))


def problem_of(config: AppConfig) -> Component:
    """Describe the problem of a run, which includes its search space.

    Args:
        config: The resolved config of the run.
    """
    problem, space = _component(config.problem), _component(config.space)
    return Component(
        problem.name,
        {
            **problem.parameters,
            "space.name": space.name,
            **{f"space.{name}": value for name, value in space.parameters.items()},
        },
    )


def setup_of(config: AppConfig, model_id: str | None) -> Setup:
    """Describe the setup of a run.

    Args:
        config: The resolved config of the run.
        model_id: Which model the surrogate was, from ``provenance.json``, or ``None``
            for a run without a surrogate.
    """
    surrogate = _component(config.surrogate)
    if config.normalization is not None:
        parameters = {
            **surrogate.parameters,
            "normalization.features": config.normalization.features.value,
            "normalization.targets": config.normalization.targets.value,
            "provenance.model_id": model_id,
        }
        # The device decides how long a run takes, not what is calculated.
        parameters.pop("device", None)
        surrogate = Component(surrogate.name, parameters)
    return Setup(
        surrogate=surrogate,
        strategy=_component(config.strategy),
        archive_management=_component(config.archive_management),
        optimizer=_component(config.optimizer),
        training_strategy=_component(config.training_strategy),
        initial_design=_component(config.initial_design),
    )


def value_text(value: object) -> str:
    """Write the value of a parameter as in a config, but text without quotation marks.

    Args:
        value: The value.
    """
    return value if isinstance(value, str) else json.dumps(value)


def _component(chosen: ComponentConfig | None) -> Component:
    """Describe a component as the config does.

    Args:
        chosen: Its section in the config, or ``None`` if there is none.
    """
    if chosen is None:
        return Component("none", {})
    return Component(chosen.name, chosen.parameters)
