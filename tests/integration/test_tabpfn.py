import sys

import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import surrogates


def test_missing_package_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tabpfn", None)  # makes the import fail
    with pytest.raises(ComponentError, match="install samabench") as caught:
        surrogates.create("tabpfn", {}, seed=1)
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY


def test_only_the_cpu_is_accepted() -> None:
    with pytest.raises(ComponentError, match="cpu") as caught:
        surrogates.create("tabpfn", {"device": "cuda"}, seed=1)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS
