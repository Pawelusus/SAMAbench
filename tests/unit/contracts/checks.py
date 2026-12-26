"""What the contract tests of all roles share."""

import importlib
import pkgutil
from typing import Any

import pytest

from samabench.registry.core import Registry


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


def check_file_names(registry: Registry[Any]) -> None:
    """Check that every file of a role registers one component, under its own name."""
    package = importlib.import_module(registry.package)
    files = [module.name for module in pkgutil.iter_modules(package.__path__)]
    assert list(registry.names()) == sorted(files)
