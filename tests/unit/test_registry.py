import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry.core import Registry


@pytest.fixture
def registry() -> Registry[dict[str, object]]:
    result: Registry[dict[str, object]] = Registry(IssueCode.UNKNOWN_OPTIMIZER)
    result.register("plain", lambda size=1: {"size": size})
    result.register("random", lambda rng, size=1: {"rng": rng, "size": size})
    return result


def test_factory_gets_its_parameters_and_the_keywords_it_declares(
    registry: Registry[dict[str, object]],
) -> None:
    assert registry.create("plain", {"size": 3}, rng="r", seed=1) == {"size": 3}
    assert registry.create("random", {}, rng="r", seed=1) == {"rng": "r", "size": 1}


def test_duplicate_name_is_refused(registry: Registry[dict[str, object]]) -> None:
    with pytest.raises(ValueError):
        registry.register("plain", dict)


@pytest.mark.parametrize(
    "name,parameters,code",
    [
        ("missing", {}, IssueCode.UNKNOWN_OPTIMIZER),
        ("plain", {"sise": 3}, IssueCode.INVALID_COMPONENT_PARAMETERS),
    ],
)
def test_bad_name_or_parameters_are_refused(
    registry: Registry[dict[str, object]],
    name: str,
    parameters: dict[str, object],
    code: IssueCode,
) -> None:
    with pytest.raises(ComponentError) as caught:
        registry.create(name, parameters, rng="r")
    assert caught.value.code is code


@pytest.mark.parametrize("reserved", ["space", "rng", "seed"])
def test_config_cannot_set_a_keyword_of_the_library(reserved: str) -> None:
    registry: Registry[object] = Registry(IssueCode.UNKNOWN_OPTIMIZER)
    registry.register("greedy", lambda space=0, rng=0, seed=0: (space, rng, seed))
    with pytest.raises(ComponentError) as caught:
        registry.create("greedy", {reserved: 1})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
