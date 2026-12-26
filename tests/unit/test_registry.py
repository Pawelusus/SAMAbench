import math
import sys
from collections.abc import Callable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any

import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry import builtins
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


MakePackage = Callable[..., Registry[Any]]


@pytest.fixture
def make_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MakePackage]:
    """Creates a package from the code of its modules and returns its registry."""

    def make(**modules: str) -> Registry[Any]:
        folder = tmp_path / "parts"
        folder.mkdir()
        (folder / "__init__.py").write_text(
            "from samabench.errors import IssueCode\n"
            "from samabench.registry.core import Registry\n"
            "registry = Registry('parts', IssueCode.UNKNOWN_OPTIMIZER)\n"
        )
        for name, code in modules.items():
            (folder / f"{name}.py").write_text(f"from parts import registry\n{code}\n")
        monkeypatch.syspath_prepend(tmp_path)
        import parts  # type: ignore[import-not-found]

        registry: Registry[Any] = parts.registry
        return registry

    yield make
    for name in [name for name in sys.modules if name.split(".")[0] == "parts"]:
        del sys.modules[name]


def component(name: str) -> str:
    return f"@registry.register({name!r}, example={{}})\ndef create():\n    return 1"


@pytest.fixture
def registry(make_package: MakePackage) -> Registry[dict[str, object]]:
    result: Registry[dict[str, object]] = make_package()
    result.register("plain", example={"size": 2})(create_plain)
    result.register("random", example={})(create_random)
    result.register("picky", example={"count": 1}, extra="colors")(create_picky)
    return result


def test_factory_gets_its_parameters_and_the_keywords_it_declares(
    registry: Registry[dict[str, object]],
) -> None:
    assert registry.create("plain", {"size": 3}, rng="r", seed=1) == {"size": 3}
    assert registry.create("random", {}, rng="r", seed=1) == {"rng": "r", "size": 1}


def test_components_are_found_in_their_package(make_package: MakePackage) -> None:
    registry = make_package(two=component("b"), one=component("a"), none="x = 1")
    assert registry.names() == ("a", "b")
    assert registry.create("b", {}) == 1


def test_nothing_is_imported_before_the_first_use(make_package: MakePackage) -> None:
    registry = make_package(one=component("a"))
    assert "parts.one" not in sys.modules
    registry.create("a", {})
    assert "parts.one" in sys.modules


def test_two_components_with_the_same_name_are_an_error(
    make_package: MakePackage,
) -> None:
    registry = make_package(one=component("a"), two=component("a"))
    with pytest.raises(ComponentError, match=r"'a'.*parts\.one.*parts\.two") as caught:
        registry.names()
    assert caught.value.code is IssueCode.COMPONENT_ERROR


def test_module_that_cannot_be_imported_is_named(make_package: MakePackage) -> None:
    registry = make_package(broken="import does_not_exist", one=component("a"))
    for _ in range(2):  # it must not be forgotten after the first error
        with pytest.raises(ComponentError, match=r"parts\.broken") as caught:
            registry.create("a", {})
        assert caught.value.code is IssueCode.COMPONENT_ERROR


@pytest.mark.parametrize(
    "registry,code",
    [
        (builtins.spaces, IssueCode.UNKNOWN_SPACE),
        (builtins.problems, IssueCode.UNKNOWN_PROBLEM),
        (builtins.initial_designs, IssueCode.UNKNOWN_INITIAL_DESIGN),
        (builtins.optimizers, IssueCode.UNKNOWN_OPTIMIZER),
        (builtins.strategies, IssueCode.UNKNOWN_STRATEGY),
        (builtins.surrogates, IssueCode.UNKNOWN_SURROGATE),
        (builtins.training_strategies, IssueCode.UNKNOWN_TRAINING_STRATEGY),
        (builtins.archive_managements, IssueCode.UNKNOWN_ARCHIVE_MANAGEMENT),
    ],
)
def test_every_role_has_a_registry_with_its_own_code(
    registry: Registry[Any], code: IssueCode
) -> None:
    with pytest.raises(ComponentError) as caught:
        registry.create("missing", {})
    assert caught.value.code is code


def test_builtin_components_are_found_and_accept_their_example() -> None:
    assert builtins.spaces.names() == ("continuous_space",)
    assert builtins.problems.names() == ("sphere",)
    assert builtins.optimizers.names() == ("random_search",)
    for registry in (builtins.spaces, builtins.problems, builtins.optimizers):
        for name in registry.names():
            registry.resolve(name, registry.registration(name).example)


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


def test_decorator_leaves_the_factory_unchanged(
    registry: Registry[dict[str, object]],
) -> None:
    assert registry.register("new", example={})(create_plain) is create_plain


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


def test_missing_package_is_reported_with_the_extra_to_install(
    registry: Registry[Any],
) -> None:
    @registry.register("heavy", example={}, extra="surrogates")
    def create_heavy() -> object:
        raise ModuleNotFoundError("No module named 'heavy_package'")

    with pytest.raises(ComponentError) as caught:
        registry.create("heavy", {})
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY
    assert "heavy_package" in str(caught.value)
    assert "samabench[surrogates]" in str(caught.value)


@pytest.mark.parametrize("reserved", ["space", "rng", "seed"])
def test_config_cannot_set_a_keyword_of_the_library(
    registry: Registry[Any], reserved: str
) -> None:
    @registry.register("greedy", example={})
    def create_greedy(space: Any = 0, rng: Any = 0, seed: Any = 0) -> object:
        return space, rng, seed

    with pytest.raises(ComponentError, match=f"cannot set {reserved}") as caught:
        registry.create("greedy", {reserved: 1})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
