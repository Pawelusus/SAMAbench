import sys

import numpy as np
import pytest

from samabench.errors import ComponentError, IssueCode
from samabench.registry.builtins import problems
from tests.unit.contracts.checks import check_problem


def test_functions_of_coco_work_like_every_other_problem() -> None:
    pytest.importorskip("cocoex", reason="needs samabench[coco]")
    check_problem("bbob")


def test_best_point_has_the_value_0() -> None:
    cocoex = pytest.importorskip("cocoex", reason="needs samabench[coco]")
    chosen = {"function": 21, "dimension": 10, "instance": 6}
    best = cocoex.BareProblem("bbob", 21, 10, 6).best_parameter()
    values = problems.create("bbob", chosen).evaluate_batch(np.array([best, -best]))
    assert values[0] == 0 < values[1]


@pytest.mark.parametrize(
    "name,number",
    [
        ("function", 0),
        ("function", 25),
        ("dimension", 7),
        ("instance", 0),
        ("instance", 2**31),
    ],
)
def test_wrong_number_is_refused_before_coco_gets_it(
    monkeypatch: pytest.MonkeyPatch, name: str, number: int
) -> None:
    # COCO ends the whole process if there is no such function.
    monkeypatch.setitem(sys.modules, "cocoex", None)
    parameters = {"function": 21, "dimension": 10, name: number}
    with pytest.raises(ComponentError, match=f"{name} must be") as caught:
        problems.create("bbob", parameters)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_missing_package_is_reported_with_the_extra_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cocoex", None)
    with pytest.raises(ComponentError, match=r"install samabench\[coco\]") as caught:
        problems.create("bbob", {"function": 21, "dimension": 10})
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY
