"""What the contract tests of all roles share."""

import importlib
import json
import pkgutil
from typing import Any, TypeVar

import numpy as np
import pytest

from samabench.archive.measured import is_finite_number
from samabench.core.search_space import SearchSpace
from samabench.managed.surrogate_runtime import SurrogateRuntime
from samabench.registry.builtins import problems, spaces, surrogates
from samabench.registry.core import Registry

T = TypeVar("T")


def every_component(registry: Registry[Any]) -> list[Any]:
    """List the names of a registry's components, for ``pytest.mark.parametrize``.

    A component that needs an optional extra is always skipped here, even if the extra is
    installed. It needs a test of its own, as for ``tabicl``.
    """
    parameters = []
    for name in registry.names():
        extra = registry.registration(name).extra
        reason = f"needs samabench[{extra}], so a test of its own checks it"
        skip = pytest.mark.skipif(extra is not None, reason=reason)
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


def check_problem(name: str) -> None:
    """Check that a problem gives every candidate in its space one finite value.

    The value must not depend on earlier calls or on the order of the candidates. A
    problem that needs an optional extra can be checked with this in its own test.
    """
    problem = problems.create(name, problems.registration(name).example)
    default = problem.default_space
    space = spaces.create(default.name, default.parameters)
    assert problem.identity == name
    assert problem.dimension == space.dimension
    rows = space.sample(np.random.default_rng(1), 5)
    values = list(problem.evaluate_batch(rows))
    assert len(values) == 5
    assert all(map(is_finite_number, values))
    assert list(problem.evaluate_batch(rows)) == values
    assert list(problem.evaluate_batch(rows[::-1])) == values[::-1]
    assert [list(problem.evaluate_batch(row[None, :]))[0] for row in rows] == values


def check_surrogate(name: str) -> None:
    """Check that a surrogate can learn and predict, called as a run would call it.

    A surrogate that needs an optional extra can be checked with this in its own test.
    """
    space = example_space()
    model = build(surrogates, name, space)
    model.prepare()
    json.dumps(model.settings, allow_nan=False)  # a run saves them
    runtime = SurrogateRuntime(model)
    rng = np.random.default_rng(1)
    candidates = space.to_features(space.sample(rng, 7))
    for measured in (model.minimum_training_samples, 20):
        rows = space.to_features(space.sample(rng, measured))
        assert runtime.unusable_rows(rows) is None
        fitness = rng.normal(size=measured)
        # The runtime refuses predictions that are not one finite number per row.
        if runtime.good_share is None:
            runtime.fit(rows, fitness)
            predictions = runtime.predict(candidates)
        else:
            runtime.fit_labels(rows, fitness < np.median(fitness))
            predictions = runtime.score(candidates)
        assert len(predictions) == len(candidates)
