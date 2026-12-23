import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry.core import Registry


def test_registry() -> None:
    r: Registry[int] = Registry(IssueCode.UNKNOWN_OPTIMIZER)
    r.register("x", lambda: 1)
    assert r.create("x") == 1
    with pytest.raises(ValueError):
        r.register("x", lambda: 2)
    with pytest.raises(ComponentError):
        r.create("missing")
