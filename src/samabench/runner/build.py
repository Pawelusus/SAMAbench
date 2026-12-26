"""Builds the components that a config names."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from samabench.config.model import AppConfig
from samabench.core.component_config import ComponentConfig
from samabench.core.initial_design import InitialDesign
from samabench.core.optimizer import Optimizer
from samabench.core.problem import Problem
from samabench.core.search_space import SearchSpace
from samabench.core.strategy import ModelManagementStrategy
from samabench.registry.builtins import (
    initial_designs,
    optimizers,
    problems,
    spaces,
    strategies,
)
from samabench.registry.core import Registry
from samabench.runner.seeding import RoleStream, role_streams

T = TypeVar("T")


@dataclass(frozen=True, slots=True, eq=False)
class RunComponents:
    """Everything a run is made of.

    Args:
        problem: The problem to optimize.
        space: The search space that all components share.
        initial_design: Chooses the candidates of the first iteration.
        optimizer: Proposes the candidates of all later iterations.
        strategy: Decides which of these candidates are evaluated.
        streams: The random numbers of each role.
        resolved_config: The config as JSON holds it, with the search space and every
            default parameter filled in.
    """

    problem: Problem
    space: SearchSpace
    initial_design: InitialDesign
    optimizer: Optimizer
    strategy: ModelManagementStrategy
    streams: Mapping[str, RoleStream]
    resolved_config: Mapping[str, Any]


def build_components(config: AppConfig) -> RunComponents:
    """Build every component of a run.

    The space comes from the config if it names one, and from the problem otherwise.

    Args:
        config: The validated config.

    Raises:
        ComponentError: If a component is unknown or cannot be built.
    """
    resolved: dict[str, Any] = config.model_dump(mode="json")
    streams = role_streams(config.experiment.seed)

    def build(
        role: str, registry: Registry[T], chosen: ComponentConfig, **reserved: Any
    ) -> T:
        """Build one component, and note all its parameters in the resolved config.

        Args:
            role: The component's section in the config.
            registry: The registry of that role.
            chosen: The component's name and parameters.
            **reserved: What the library supplies to it.
        """
        parameters = registry.resolve(chosen.name, chosen.parameters)
        resolved[role] = {"name": chosen.name, "parameters": parameters}
        if role in streams:
            reserved |= {"rng": streams[role].rng, "seed": streams[role].seed}
        return registry.create(chosen.name, chosen.parameters, **reserved)

    problem = build("problem", problems, config.problem)
    space = build("space", spaces, config.space or problem.default_space)
    return RunComponents(
        problem=problem,
        space=space,
        initial_design=build(
            "initial_design", initial_designs, config.initial_design, space=space
        ),
        optimizer=build("optimizer", optimizers, config.optimizer, space=space),
        strategy=build("strategy", strategies, config.strategy, space=space),
        streams=streams,
        resolved_config=resolved,
    )
