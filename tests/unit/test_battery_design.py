import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from samabench.core.constants import ObjectiveDirection
from samabench.errors import ComponentError, IssueCode
from samabench.problems.battery_design import BatteryDesign
from samabench.registry.builtins import problems

CANDIDATE = np.array([[80, 70, 12, 0.3, 0.4, 5, 6]])
TELEMETRY = "PYBAMM_DISABLE_TELEMETRY"


def test_value_is_the_mean_energy_of_all_discharges_per_litre() -> None:
    # 80 + 70 + 12 micrometres and 28 for the foils, times 0.1027 square metres
    values = BatteryDesign(lambda cell: [20, 10]).evaluate_batch(CANDIDATE)
    assert values == pytest.approx((768.7,), abs=0.1)


def test_candidate_is_translated_for_pybamm() -> None:
    cell: dict[str, float] = {}

    def simulate(parameters: dict[str, float]) -> list[float]:
        cell.update(parameters)
        return [1]

    BatteryDesign(simulate).evaluate_batch(CANDIDATE)
    assert cell["Positive electrode thickness [m]"] == pytest.approx(70e-6)
    assert cell["Positive particle radius [m]"] == pytest.approx(6e-6)
    # Whatever is not a pore stores energy.
    share = "Positive electrode active material volume fraction"
    assert cell[share] == pytest.approx(0.6)


def test_failed_simulation_makes_the_value_0() -> None:
    assert BatteryDesign(lambda cell: None).evaluate_batch(CANDIDATE) == (0,)


def test_number_of_cycles_cannot_be_negative() -> None:
    with pytest.raises(ComponentError, match="cycles must be at least 0") as caught:
        problems.create("battery_design", {"cycles": -1})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


@pytest.mark.parametrize("discharges", [[], [[0.4, 25]], [[5, -273.15]]])
def test_impossible_discharges_are_refused(discharges: list[list[float]]) -> None:
    with pytest.raises(ComponentError, match="discharges") as caught:
        problems.create("battery_design", {"discharges": discharges})
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_high_values_are_better_and_the_bounds_are_fixed() -> None:
    assert BatteryDesign.objective_direction is ObjectiveDirection.MAXIMIZE
    assert not BatteryDesign.space_replaceable


def test_missing_package_is_reported_with_the_extra_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pybamm", None)
    with pytest.raises(ComponentError, match=r"install samabench\[battery\]") as caught:
        problems.create("battery_design", {})
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY


@pytest.mark.parametrize("chosen,used", [(None, "true"), ("false", "false")])
def test_no_usage_data_is_sent_unless_the_user_allows_it(
    monkeypatch: pytest.MonkeyPatch, chosen: str | None, used: str
) -> None:
    monkeypatch.setitem(sys.modules, "pybamm", SimpleNamespace())
    monkeypatch.setenv(TELEMETRY, chosen or "")
    if chosen is None:
        monkeypatch.delenv(TELEMETRY)
    problems.create("battery_design", {})
    assert os.environ[TELEMETRY] == used
