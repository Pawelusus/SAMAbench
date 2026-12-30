"""Says which problem and which setup a run had, and how to name them."""

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

from samabench.config.model import AppConfig
from samabench.core.component_config import ComponentConfig

_MISSING = object()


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
# The names of folders leave these out if all setups agree on them.
_RARELY_COMPARED = ("training_strategy", "initial_design")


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


def differing_parts(setups: Iterable[Setup]) -> tuple[str, ...]:
    """List the parts that are needed to tell setups apart.

    Args:
        setups: The setups to compare.

    Returns:
        The names of all parts in which any two of them differ, or only ``surrogate`` if
        they are all equal.
    """
    different = set(setups)
    return tuple(
        part for part in PARTS if len({getattr(setup, part) for setup in different}) > 1
    ) or ("surrogate",)


def full_name(component: Component) -> str:
    """Name a component, with the numbers of a function of COCO.

    ``bbob`` has 24 functions with many instances, so its own name says little.

    Args:
        component: The component.

    Returns:
        Its name in a config, or a name such as ``bbob_f21_i3_d10`` for ``bbob``:
        function 21, instance 3, 10 variables.
    """
    if component.name != "bbob":
        return component.name
    return "bbob_f{function}_i{instance}_d{dimension}".format(**component.parameters)


def label_components(components: Iterable[Component]) -> dict[Component, str]:
    """Give components names that tell them apart.

    Args:
        components: Problems, or the same part of several setups.

    Returns:
        The full name of each component. Those that share it also show the parameters in
        which they differ, such as ``best_measured(max_size=30)``. Values from another
        section or file are shown only if the names would still be equal without them.
    """
    alike: dict[str, list[Component]] = {}
    for component in dict.fromkeys(components):
        alike.setdefault(full_name(component), []).append(component)
    return {
        component: label
        for group in alike.values()
        for component, label in zip(group, _labels(group), strict=True)
    }


def folder_names(setups: Iterable[Setup]) -> dict[Setup, str]:
    """Name the folders for several setups.

    Args:
        setups: The setups. The same one can occur more than once.

    Returns:
        A name for each setup, such as
        ``rbf-preselection-best_measured-max_size-30-genetic_algorithm``. It has only
        letters, digits, ``-`` and ``_``. The training strategy and the initial design are
        part of it only if the setups differ in them, and parameters only where
        ``label_components`` shows them.
    """
    different = list(dict.fromkeys(setups))
    differing = differing_parts(different)
    labels = {
        part: label_components(getattr(setup, part) for setup in different)
        for part in PARTS
        if part in differing or part not in _RARELY_COMPARED
    }
    names = {}
    for setup in different:
        name = "-".join(labels[part][getattr(setup, part)] for part in labels)
        name = re.sub(r"[(=]|, ", "-", name).replace(")", "")
        names[setup] = re.sub(r"[^A-Za-z0-9_-]", "_", name)
    return names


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


def _labels(alike: Sequence[Component]) -> list[str]:
    """Name different components that have the same name.

    Args:
        alike: The components, at least one.

    Returns:
        One text for each, in the same order.
    """
    first = alike[0].parameters
    differing = [
        name
        for name in sorted({name for other in alike for name in other.parameters})
        if any(
            other.parameters.get(name, _MISSING) != first.get(name, _MISSING)
            for other in alike
        )
    ]
    own = [name for name in differing if "." not in name]
    labels = [_label(component, own) for component in alike]
    if len(set(labels)) == len(alike):
        return labels
    others = [name for name in differing if "." in name]
    return [_label(component, own + others) for component in alike]


def _label(component: Component, shown: Iterable[str]) -> str:
    """Write a component as text, such as ``best_measured(max_size=30)``.

    Args:
        component: The component.
        shown: The names of the parameters to show. Those it does not have are left out.
    """
    values = ", ".join(
        f"{name}={value_text(component.parameters[name])}"
        for name in shown
        if name in component.parameters
    )
    name = full_name(component)
    return f"{name}({values})" if values else name
