"""Checks that the components of a run fit together, before anything is evaluated."""

from samabench.config.model import AppConfig
from samabench.core.constants import TargetNormalization
from samabench.core.strategy import OptimizerDeclarations
from samabench.core.surrogate import (
    ClassificationSurrogateModel,
    InContextSurrogateModel,
)
from samabench.errors import ConfigurationError, IssueCode
from samabench.runner.build import RunComponents


def check_components(config: AppConfig, parts: RunComponents) -> OptimizerDeclarations:
    """Refuse components that cannot work together.

    Args:
        config: The validated config.
        parts: The components built from it.

    Returns:
        What the strategy and the run have to know about the optimizer.

    Raises:
        ConfigurationError: With the code ``INCOMPATIBLE_COMPONENTS``. The message names
            the components and the reason.
    """
    _check_space(config, parts)
    _check_surrogate_sections(config, parts)
    _check_classification(config, parts)
    _check_initial_design(config, parts)
    _check_measurements(config, parts)
    optimizer = parts.optimizer
    declarations = OptimizerDeclarations(
        batch_size=optimizer.batch_size,
        rows_per_ask=_rows_per_ask(parts),
        group_quota_total=optimizer.group_quota_total,
    )
    try:
        parts.strategy.check(declarations)
    except ConfigurationError as error:
        raise _incompatible(
            f"the strategy {parts.strategy.identity!r} and the optimizer "
            f"{optimizer.identity!r} do not fit together: {error}"
        ) from error
    return declarations


def _check_space(config: AppConfig, parts: RunComponents) -> None:
    """Check that the search space suits the problem and the optimizer.

    Args:
        config: The validated config.
        parts: The components built from it.
    """
    problem, space, optimizer = parts.problem, parts.space, parts.optimizer
    if config.space is not None and not problem.space_replaceable:
        fixed = problem.default_space
        # A saved config always names the space, and has to run again as it is.
        if (config.space.name, config.space.parameters) != (
            fixed.name,
            fixed.parameters,
        ):
            raise _incompatible(
                f"the problem {problem.identity!r} has a fixed search space; remove the "
                "space section from the config"
            )
    if space.dimension != problem.dimension:
        raise _incompatible(
            f"the search space has {space.dimension} variables, but the problem "
            f"{problem.identity!r} has {problem.dimension}"
        )
    if optimizer.space is not space:
        raise _incompatible(
            f"the optimizer {optimizer.identity!r} does not use the search space of "
            "the run"
        )


def _check_surrogate_sections(config: AppConfig, parts: RunComponents) -> None:
    """Check that the config describes a surrogate exactly if the strategy uses one.

    Args:
        config: The validated config.
        parts: The components built from it.
    """
    sections = {
        "surrogate": config.surrogate,
        "normalization": config.normalization,
        "training_strategy": config.training_strategy,
        "archive_management": config.archive_management,
    }
    given = [name for name, section in sections.items() if section is not None]
    missing = [name for name in sections if name not in given]
    strategy = parts.strategy
    if strategy.uses_surrogate and missing:
        raise _incompatible(
            f"the strategy {strategy.identity!r} uses a surrogate, so the config also "
            f"needs these sections: {', '.join(missing)}"
        )
    if given and not strategy.uses_surrogate:
        raise _incompatible(
            f"the strategy {strategy.identity!r} uses no surrogate; remove these "
            f"sections from the config: {', '.join(given)}"
        )


def _check_classification(config: AppConfig, parts: RunComponents) -> None:
    """Check that the rest of the run suits a classification surrogate.

    Args:
        config: The validated config.
        parts: The components built from it.
    """
    surrogate, strategy = parts.surrogate, parts.strategy
    if surrogate is None or config.surrogate is None:
        return
    if not isinstance(surrogate.model, ClassificationSurrogateModel):
        return
    name, targets = config.surrogate.name, surrogate.normalization.targets
    if not strategy.accepts_scores:
        raise _incompatible(
            f"the strategy {strategy.identity!r} needs predicted fitness values, but the "
            f"surrogate {name!r} only returns scores; choose a strategy that works with "
            "scores, such as 'preselection'"
        )
    if targets is not TargetNormalization.IDENTITY:
        raise _incompatible(
            f"normalization.targets is {targets.value!r}, but the surrogate {name!r} "
            "learns only which measurements are good, not their fitness values; set it "
            "to 'identity'"
        )


def _check_initial_design(config: AppConfig, parts: RunComponents) -> None:
    """Check that the initial design is large enough and fits into the budget.

    Args:
        config: The validated config.
        parts: The components built from it.
    """
    size, optimizer = parts.initial_design.size, parts.optimizer
    if size < optimizer.minimum_initial_points:
        raise _incompatible(
            f"the initial design has {size} candidates, but the optimizer "
            f"{optimizer.identity!r} needs at least {optimizer.minimum_initial_points}"
        )
    budget = config.experiment.evaluation_budget
    if size > budget:
        raise _incompatible(
            f"the initial design has {size} candidates, but the evaluation budget is "
            f"only {budget}"
        )


def _check_measurements(config: AppConfig, parts: RunComponents) -> None:
    """Check that every fit can get a number of measurements the surrogate can use.

    Args:
        config: The validated config.
        parts: The components built from it.
    """
    surrogate = parts.surrogate
    if surrogate is None or config.surrogate is None:
        return
    name, model = config.surrogate.name, surrogate.model
    minimum, size = model.minimum_training_samples, parts.initial_design.size
    if size < minimum:
        raise _incompatible(
            f"the initial design has {size} candidates, but the surrogate {name!r} "
            f"needs at least {minimum} measurements"
        )
    most = surrogate.archive_management.maximum_rows(
        config.experiment.evaluation_budget
    )
    if most < minimum:
        raise _incompatible(
            f"archive management selects at most {most} measurements, but the "
            f"surrogate {name!r} needs at least {minimum}"
        )
    if isinstance(model, InContextSurrogateModel) and most > model.maximum_context_size:
        raise _incompatible(
            f"archive management can select {most} measurements, but the surrogate "
            f"{name!r} takes at most {model.maximum_context_size}; choose a rule "
            "with a lower max_size"
        )


def _rows_per_ask(parts: RunComponents) -> int:
    """Decide how many candidates the optimizer proposes in each generation.

    Args:
        parts: The components of the run.

    Returns:
        The number the strategy wants, or the optimizer's own if the strategy wants
        none or can do without it.
    """
    strategy, optimizer = parts.strategy, parts.optimizer
    count, required = strategy.ask_count(optimizer.batch_size)
    if count is None:
        return optimizer.batch_size
    if optimizer.accepts_ask_count(count):
        return count
    if required:
        raise _incompatible(
            f"the strategy {strategy.identity!r} needs {count} candidates per "
            f"generation, which the optimizer {optimizer.identity!r} cannot propose"
        )
    return optimizer.batch_size


def _incompatible(message: str) -> ConfigurationError:
    """Build the error for components that do not fit together.

    Args:
        message: Which components, and why.
    """
    return ConfigurationError(IssueCode.INCOMPATIBLE_COMPONENTS, message)
