"""Tests of the battery problem with the real PyBaMM."""

import numpy as np
import pytest

from samabench.problems import battery_design
from samabench.registry.builtins import problems
from tests.unit.contracts.checks import check_problem

pytestmark = pytest.mark.slow
ORIGINAL_CELL = (85.2, 75.6, 12, 0.25, 0.335, 5.86, 5.22)


def test_battery_works_like_every_other_problem() -> None:
    pytest.importorskip("pybamm", reason="needs samabench[battery]")
    check_problem("battery_design")


@pytest.mark.parametrize(
    "cycles,candidate,value",
    [
        (0, ORIGINAL_CELL, 599.35),
        (0, (80, 80, 12, 0.3, 0.3, 5, 5), 599.84),
        (2, ORIGINAL_CELL, 554.282),
    ],
)
def test_known_cell_has_the_right_value(
    cycles: int, candidate: tuple[float, ...], value: float
) -> None:
    pytest.importorskip("pybamm", reason="needs samabench[battery]")
    problem = problems.create("battery_design", {"cycles": cycles})
    values = problem.evaluate_batch(np.array([candidate]))
    assert values == pytest.approx((value,), abs=0.05)


@pytest.mark.parametrize(
    "current",
    [
        pytest.param(2000, id="equations without a solution"),
        pytest.param(400, id="voltage too low from the start"),
        pytest.param(0.001, id="not empty after 24 hours"),
    ],
)
def test_discharge_that_does_not_work_is_a_failed_simulation(
    monkeypatch: pytest.MonkeyPatch, current: float
) -> None:
    pybamm = pytest.importorskip("pybamm", reason="needs samabench[battery]")
    monkeypatch.setattr(battery_design, "_DISCHARGES", ((current, 25),))
    assert battery_design._simulate(pybamm, 0, {}) is None


@pytest.mark.parametrize("cycles", [1, 3])
def test_cell_that_dies_while_it_ages_is_a_failed_simulation(
    monkeypatch: pytest.MonkeyPatch, cycles: int
) -> None:
    pybamm = pytest.importorskip("pybamm", reason="needs samabench[battery]")
    # The film closes the pores between these small particles during the first cycle.
    film = {**battery_design._FILM, "SEI porosity change": "true"}
    monkeypatch.setattr(battery_design, "_FILM", film)
    cell = np.array([73.49, 67.82, 8.01, 0.21, 0.44, 1.03, 1])
    parameters = battery_design._to_parameters(cell)
    assert battery_design._simulate(pybamm, cycles, parameters) is None


def test_mistake_in_the_parameters_is_not_a_failed_simulation() -> None:
    pybamm = pytest.importorskip("pybamm", reason="needs samabench[battery]")
    mistake = {"Negative particle radius [m]": float("nan")}
    with pytest.raises(ValueError, match="particle radius"):
        battery_design._simulate(pybamm, 0, mistake)
