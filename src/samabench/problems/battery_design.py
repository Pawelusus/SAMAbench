"""The battery problem: choose layers that store much energy in little space."""

import os
from collections.abc import Callable, Sequence
from functools import partial
from typing import Annotated, Any, Final

import numpy as np
from pydantic import Field

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.component_config import ComponentConfig
from samabench.core.constants import ObjectiveDirection
from samabench.registry.builtins import problems

# PyBaMM ends a discharge after 24 hours. With less current, the cells that store the most
# would not be empty by then, and count as failed.
Amperes = Annotated[float, Field(ge=0.5)]
Celsius = Annotated[float, Field(gt=-273.15)]
Discharges = Annotated[tuple[tuple[Amperes, Celsius], ...], Field(min_length=1)]

# PyBaMM's name of each variable and its bounds. Lengths are in micrometres here and in
# metres in PyBaMM, which marks them with "[m]".
_VARIABLES = (
    ("Negative electrode thickness [m]", 40.0, 120.0),
    ("Positive electrode thickness [m]", 40.0, 120.0),
    ("Separator thickness [m]", 8.0, 25.0),
    ("Negative electrode porosity", 0.2, 0.5),
    ("Positive electrode porosity", 0.2, 0.5),
    ("Negative particle radius [m]", 1.0, 10.0),
    ("Positive particle radius [m]", 1.0, 10.0),
)
# The first three variables are layers. The copper and the aluminium foil are the others.
_LAYERS = 3
_FOILS = 12.0 + 16.0
_MICROMETRE = 1e-6
# The size of the layers, if they are unrolled, in square metres.
_AREA = 0.065 * 1.58
_EMPTY_AT = 2.5  # volts
# How the cell ages: each time it is used and charged, a film on the particles of the
# negative electrode takes up lithium.
_CYCLE = (
    f"Discharge at 5 A until {_EMPTY_AT} V",
    "Charge at 1.5 A until 4.2 V",
    "Hold at 4.2 V until 0.05 A",
)
_CYCLE_CELSIUS = 25.0
# The film should also narrow the pores, but PyBaMM then leaves all salt in what is left
# of them, and old cells deliver more than new ones.
_FILM = {"SEI": "ec reaction limited"}


class BatteryDesign:
    """Maximizes the energy that a battery cell delivers for each litre of its layers.

    The charged cell is discharged under one or more conditions. The value is the mean
    energy of all discharges in watt-hours per litre, or 0 if one of the simulations
    failed.

    Args:
        simulate: Gets PyBaMM's parameters to change. It returns the energy of each
            discharge in watt-hours, or None if a simulation failed.
    """

    identity = "battery_design"
    objective_direction = ObjectiveDirection.MAXIMIZE
    dimension = len(_VARIABLES)
    space_replaceable = False

    def __init__(
        self, simulate: Callable[[dict[str, float]], Sequence[float] | None]
    ) -> None:
        self._simulate: Final = simulate

    @property
    def default_space(self) -> ComponentConfig:
        """The bounds of the seven variables."""
        _, lower, upper = zip(*_VARIABLES, strict=True)
        return ComponentConfig(
            "continuous_space", {"lower": list(lower), "upper": list(upper)}
        )

    def evaluate_batch(self, X: FloatMatrix) -> tuple[float, ...]:
        """Simulate one cell after the other.

        Args:
            X: One candidate per row.

        Returns:
            One objective value per row, in the same order.
        """
        return tuple(map(self._evaluate, X))

    def _evaluate(self, candidate: FloatVector) -> float:
        """Calculate the value of one candidate.

        Args:
            candidate: The seven variables, in the order of ``default_space``.
        """
        energies = self._simulate(_to_parameters(candidate))
        if energies is None:
            return 0.0
        thickness = (float(candidate[:_LAYERS].sum()) + _FOILS) * _MICROMETRE
        litres = thickness * _AREA * 1000
        return sum(energies) / len(energies) / litres


def _to_parameters(candidate: FloatVector) -> dict[str, float]:
    """Translate a candidate into the parameters of PyBaMM.

    Args:
        candidate: The seven variables, in the order of ``default_space``.
    """
    parameters = {
        name: float(value) * (_MICROMETRE if name.endswith("[m]") else 1)
        for (name, _, _), value in zip(_VARIABLES, candidate, strict=True)
    }
    # Whatever is not a pore is material that stores energy.
    for electrode in ("Negative", "Positive"):
        porosity = parameters[f"{electrode} electrode porosity"]
        name = f"{electrode} electrode active material volume fraction"
        parameters[name] = 1 - porosity
    return parameters


def _simulate(
    pybamm: Any, cycles: int, discharges: Discharges, parameters: dict[str, float]
) -> list[float] | None:
    """Simulate how a charged cell ages and what it delivers afterwards.

    Args:
        pybamm: The package PyBaMM.
        cycles: How often the cell is used and charged again before it is measured.
        discharges: The current in amperes and the temperature in degrees Celsius of each
            discharge.
        parameters: What to change in PyBaMM's description of the cell LG M50.

    Returns:
        The energy of each discharge in watt-hours, or None if a simulation failed.
    """
    model = pybamm.lithium_ion.DFN(_FILM if cycles else {})
    if cycles:
        aged = _solve(pybamm, model, parameters, _CYCLE_CELSIUS, [_CYCLE] * cycles)
        # PyBaMM stops without an error if the cell cannot go on.
        if (
            aged is None
            or len(aged.cycles) < cycles
            or abs(aged["Current [A]"].entries[-1]) > 0.051
        ):
            return None
        model = model.set_initial_conditions_from(aged, inplace=False)
    energies = []
    for current, celsius in discharges:
        step = f"Discharge at {current} A until {_EMPTY_AT} V"
        solution = _solve(pybamm, model, parameters, celsius, [step])
        if solution is None:
            return None
        volts, amperes, hours = (
            solution[name].entries
            for name in ("Voltage [V]", "Current [A]", "Time [h]")
        )
        # The cell did not get empty.
        if volts[-1] > _EMPTY_AT + 0.001:
            return None
        energies.append(float(np.trapezoid(volts * amperes, hours)))
    return energies


def _solve(
    pybamm: Any,
    model: Any,
    parameters: dict[str, float],
    celsius: float,
    steps: Sequence[str | tuple[str, ...]],
) -> Any:
    """Simulate a cell that is used at one temperature.

    Args:
        pybamm: The package PyBaMM.
        model: The equations and the state in which the cell starts.
        parameters: What to change in PyBaMM's description of the cell LG M50.
        celsius: The temperature in degrees Celsius.
        steps: What is done with the cell, as PyBaMM's ``Experiment`` expects it.

    Returns:
        PyBaMM's solution, or None if there is none.
    """
    kelvin = celsius + 273.15
    cell = pybamm.ParameterValues("Chen2020")
    cell.update(parameters)
    cell.update({"Ambient temperature [K]": kelvin, "Initial temperature [K]": kelvin})
    simulation = pybamm.Simulation(
        model,
        parameter_values=cell,
        experiment=pybamm.Experiment(steps),
        # With PyBaMM's own tolerance of 1e-4, about 1% of the best designs fail.
        solver=pybamm.IDAKLUSolver(rtol=1e-6, atol=1e-6),
    )
    try:
        # Only the last cycle is needed. Without this, each one stays in the memory.
        solution = simulation.solve(save_at_cycles=[len(steps)], calc_esoh=False)
    except pybamm.SolverError:
        return None
    # The voltage was too low from the start.
    return None if isinstance(solution, pybamm.EmptySolution) else solution


@problems.register("battery_design", example={}, extra="battery")
def create_battery_design(
    *, cycles: int = 0, discharges: Discharges = ((5.0, 25.0), (15.0, 15.0))
) -> BatteryDesign:
    """Build ``battery_design``.

    Args:
        cycles: How often the cell is used and charged again before its energy is
            measured, at least 0. With 0, the cell is new.
        discharges: How its energy is measured, at least one pair of the current in
            amperes, at least 0.5, and the temperature in degrees Celsius. Every
            discharge starts with the same charged cell.

    Raises:
        ValueError: If ``cycles`` is negative.
    """
    if cycles < 0:
        raise ValueError("cycles must be at least 0")
    # Without this, the first import asks whether PyBaMM may collect usage data.
    os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")
    import pybamm

    return BatteryDesign(partial(_simulate, pybamm, cycles, discharges))
