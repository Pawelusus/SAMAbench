"""What the contract tests of all roles share."""

import importlib
import pkgutil
from typing import Any, TypeVar

import numpy as np
import pytest

from samabench.core.search_space import SearchSpace
from samabench.registry.builtins import spaces
from samabench.registry.core import Registry

T = TypeVar("T")


def every_component(registry: Registry[Any]) -> list[Any]:
    """List the names of a registry's components, for ``pytest.mark.parametrize``.

    A component that needs an optional extra is shown as skipped.
    """
    parameters = []
    for name in registry.names():
        extra = registry.registration(name).extra
        skip = pytest.mark.skipif(extra is not None, reason=f"needs samabench[{extra}]")
        parameters.append(pytest.param(name, marks=skip))
    return parameters


def example_space() -> SearchSpace:
    """Build a space of two variables with different ranges, not centered on 0."""
    return spaces.create("continuous_space", {"lower": [-3, 10], "upper": [1, 200]})


def build(registry: Registry[T], name: str, space: SearchSpace, seed: int = 1) -> T:
    """Build a component from its example, as a run with this seed would."""
    example = registry.registration(name).example
    rng = np.random.default_rng(seed)
    return registry.create(name, example, space=space, rng=rng, seed=seed)


def check_file_names(registry: Registry[Any]) -> None:
    """Check that every file of a role registers one component, under its own name."""
    package = importlib.import_module(registry.package)
    files = [module.name for module in pkgutil.iter_modules(package.__path__)]
    assert list(registry.names()) == sorted(files)
