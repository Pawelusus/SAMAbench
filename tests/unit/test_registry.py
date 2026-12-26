import math
from enum import StrEnum
from typing import Any

import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry.core import Registry


class Color(StrEnum):
    RED = "red"
    BLUE = "blue"


def create_plain(*, size: int = 1) -> dict[str, object]:
    return {"size": size}


def create_random(*, rng: object, size: int = 1) -> dict[str, object]:
    return {"rng": rng, "size": size}


def create_picky(
    *,
    count: int,
    scale: float = 1.0,
    limit: int | None = None,
    color: Color = Color.RED,
) -> dict[str, object]:
    return {"count": count, "scale": scale, "limit": limit, "color": color}


@pytest.fixture
def registry() -> Registry[dict[str, object]]:
    result: Registry[dict[str, object]] = Registry(IssueCode.UNKNOWN_OPTIMIZER)
    result.register("plain", example={"size": 2})(create_plain)
    result.register("random", example={})(create_random)
    result.register("picky", example={"count": 1}, extra="colors")(create_picky)
    return result


def test_factory_gets_its_parameters_and_the_keywords_it_declares(
    registry: Registry[dict[str, object]],
) -> None:
    assert registry.create("plain", {"size": 3}, rng="r", seed=1) == {"size": 3}
    assert registry.create("random", {}, rng="r", seed=1) == {"rng": "r", "size": 1}


def test_duplicate_name_is_refused(registry: Registry[dict[str, object]]) -> None:
    with pytest.raises(ValueError):
        registry.register("plain", example={})(create_plain)


def test_parameter_without_a_type_is_refused(
    registry: Registry[dict[str, object]],
) -> None:
    with pytest.raises(TypeError, match="size"):
        registry.register("untyped", example={})(lambda size: {"size": size})


def test_registration_tells_the_example_and_the_extra(
    registry: Registry[dict[str, object]],
) -> None:
    assert registry.registration("plain").example == {"size": 2}
    assert registry.registration("plain").extra is None
    assert registry.registration("picky").extra == "colors"


def test_decorator_leaves_the_factory_unchanged() -> None:
    registry: Registry[dict[str, object]] = Registry(IssueCode.UNKNOWN_OPTIMIZER)
    assert registry.register("plain", example={})(create_plain) is create_plain


def test_unknown_name_is_refused(registry: Registry[dict[str, object]]) -> None:
    with pytest.raises(ComponentError) as caught:
        registry.create("missing", {})
    assert caught.value.code is IssueCode.UNKNOWN_OPTIMIZER


def test_defaults_are_added(registry: Registry[dict[str, object]]) -> None:
    assert registry.resolve("picky", {"count": 3}) == {
        "count": 3,
        "scale": 1.0,
        "limit": None,
        "color": Color.RED,
    }


@pytest.mark.parametrize(
    "name,value,expected",
    [
        ("scale", 2, 2.0),
        ("limit", None, None),
        ("limit", 5, 5),
        ("color", "blue", Color.BLUE),
    ],
)
def test_valid_parameter_gets_the_type_its_factory_declares(
    registry: Registry[dict[str, object]], name: str, value: object, expected: object
) -> None:
    result = registry.create("picky", {"count": 3, name: value})[name]
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "name,value",
    [
        ("count", True),
        ("count", 2.5),
        ("count", 2.0),
        ("count", "3"),
        ("count", None),
        ("scale", True),
        ("scale", math.nan),
        ("scale", None),
        ("limit", 1.5),
        ("color", "green"),
        ("cuont", 3),
    ],
)
def test_invalid_parameter_is_refused_and_named(
    registry: Registry[dict[str, object]], name: str, value: object
) -> None:
    with pytest.raises(ComponentError, match=name) as caught:
        registry.resolve("picky", {"count": 3, name: value})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_value_that_json_cannot_hold_is_refused(
    registry: Registry[dict[str, object]],
) -> None:
    with pytest.raises(ComponentError) as caught:
        registry.resolve("picky", {"count": object()})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_missing_parameter_is_refused(registry: Registry[dict[str, object]]) -> None:
    with pytest.raises(ComponentError, match="count") as caught:
        registry.create("picky", {})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_missing_package_is_reported_with_the_extra_to_install() -> None:
    registry: Registry[object] = Registry(IssueCode.UNKNOWN_OPTIMIZER)

    @registry.register("heavy", example={}, extra="surrogates")
    def create_heavy() -> object:
        raise ModuleNotFoundError("No module named 'heavy_package'")

    with pytest.raises(ComponentError) as caught:
        registry.create("heavy", {})
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY
    assert "heavy_package" in str(caught.value)
    assert "samabench[surrogates]" in str(caught.value)


@pytest.mark.parametrize("reserved", ["space", "rng", "seed"])
def test_config_cannot_set_a_keyword_of_the_library(reserved: str) -> None:
    registry: Registry[object] = Registry(IssueCode.UNKNOWN_OPTIMIZER)

    @registry.register("greedy", example={})
    def create_greedy(space: Any = 0, rng: Any = 0, seed: Any = 0) -> object:
        return space, rng, seed

    with pytest.raises(ComponentError, match=f"cannot set {reserved}") as caught:
        registry.create("greedy", {reserved: 1})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
