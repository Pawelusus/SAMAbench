"""Builds the components that a config names."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

from samabench.config.model import AppConfig
from samabench.core.archive_management import ArchiveManagement
from samabench.core.component_config import ComponentConfig
from samabench.core.initial_design import InitialDesign
from samabench.core.optimizer import Optimizer
from samabench.core.problem import Problem
from samabench.core.search_space import SearchSpace
from samabench.core.strategy import ModelManagementStrategy
from samabench.core.surrogate import BaseSurrogate
from samabench.core.training import TrainingStrategy
from samabench.managed.normalization import Normalization
from samabench.registry.builtins import (
    archive_managements,
    initial_designs,
    optimizers,
    problems,
    spaces,
    strategies,
    surrogates,
    training_strategies,
)
from samabench.registry.core import Registry
from samabench.runner.seeding import RoleStream, role_streams

T = TypeVar("T")


@dataclass(frozen=True, slots=True, eq=False)
class SurrogateComponents:
    """The surrogate of a run and everything that decides how it is used.

    Args:
        model: Predicts the fitness of candidates, or gives them scores.
        normalization: What is scaled for the model.
        training_strategy: Decides when the model is fitted.
        archive_management: Selects the measurements for each fit.
    """

    model: BaseSurrogate
    normalization: Normalization
    training_strategy: TrainingStrategy
    archive_management: ArchiveManagement


@dataclass(frozen=True, slots=True, eq=False)
class RunComponents:
    """Everything a run is made of.

    Args:
        problem: The problem to optimize.
        space: The search space that all components share.
        initial_design: Chooses the candidates of the first iteration.
        optimizer: Proposes the candidates of all later iterations.
        strategy: Decides which of these candidates are evaluated.
        surrogate: The surrogate and what belongs to it, or ``None`` if the strategy
            uses none or a section of the config is missing.
        streams: The random numbers of each role.
        resolved_config: The config as JSON holds it, with the search space and every
            default parameter filled in.
    """

    problem: Problem
    space: SearchSpace
    initial_design: InitialDesign
    optimizer: Optimizer
    strategy: ModelManagementStrategy
    surrogate: SurrogateComponents | None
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
    strategy = build("strategy", strategies, config.strategy, space=space)
    surrogate = None
    if (
        strategy.uses_surrogate
        and config.surrogate
        and config.normalization
        and config.training_strategy
        and config.archive_management
    ):
        surrogate = SurrogateComponents(
            model=build("surrogate", surrogates, config.surrogate, space=space),
            normalization=config.normalization,
            training_strategy=build(
                "training_strategy",
                training_strategies,
                config.training_strategy,
                space=space,
            ),
            archive_management=build(
                "archive_management",
                archive_managements,
                config.archive_management,
                space=space,
            ),
        )
    return RunComponents(
        problem=problem,
        space=space,
        initial_design=build(
            "initial_design", initial_designs, config.initial_design, space=space
        ),
        optimizer=build("optimizer", optimizers, config.optimizer, space=space),
        strategy=strategy,
        surrogate=surrogate,
        streams=streams,
        resolved_config=resolved,
    )
