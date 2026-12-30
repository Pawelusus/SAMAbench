from math import pi
from typing import Any

import numpy as np
import pytest

from samabench.core.constants import ObjectiveDirection
from samabench.errors import ComponentError, IssueCode
from samabench.problems.cantilever_beam import CantileverBeam, create_cantilever_beam
from samabench.registry.builtins import problems, spaces

ONE_BAR = [1, 0.5, 0, 2, 0.3]
# Two bars that meet at the force, and one along the fixed edge.
THREE_BARS = [
    *(1, 0.75, -0.25, 2.1, 0.2),
    *(1, 0.25, 0.25, 2.1, 0.2),
    *(0.3, 0.5, pi / 2, 1, 0.1),
]
LOWER_AND_UPPER_HALF = [1, 0.25, 0, 2.5, 0.5, 1, 0.75, 0, 2.5, 0.5]


def test_solid_plate_bends_as_far_as_beam_theory_says() -> None:
    length, stiffness, poisson_ratio = 2, 1, 0.3
    bending = 4 * length**3 / stiffness
    shear = 6 / 5 * length * 2 * (1 + poisson_ratio) / stiffness
    # The theory leaves out that a force on a single point dents the plate.
    simulated = CantileverBeam(3, 0.4).bending(np.ones((100, 50)))
    assert simulated == pytest.approx(bending + shear, rel=0.05)


@pytest.mark.parametrize(
    "parameters,bars,value",
    [
        # Both were calculated with another program, which solves the equations in
        # another way.
        ({}, ONE_BAR * 3, 1.458806),
        ({}, THREE_BARS, 0.385904),
        # As stiff as the solid plate, but with 0.6 more material than allowed.
        ({}, LOWER_AND_UPPER_HALF + ONE_BAR, 5 * 0.6),
        ({"bars": 2}, LOWER_AND_UPPER_HALF, 5 * 0.6),
        ({"material_limit": 0.7}, LOWER_AND_UPPER_HALF + ONE_BAR, 5 * 0.3),
    ],
)
def test_known_beams_have_the_right_value(
    parameters: dict[str, Any], bars: list[float], value: float
) -> None:
    problem = create_cantilever_beam(**parameters)
    candidate = np.array([bars])
    space = spaces.create("continuous_space", problem.default_space.parameters)
    assert space.contains(candidate).all()
    assert problem.evaluate_batch(candidate) == pytest.approx((value,), abs=1e-6)


def test_bar_fills_as_much_of_the_plate_as_its_area() -> None:
    length, thickness, area_of_plate = 0.5, 0.2, 2
    bars = [1, 0.5, pi / 6, length, thickness] * 3
    material = CantileverBeam(3, 0.4).material(np.array(bars))
    assert material.mean() == pytest.approx(
        length * thickness / area_of_plate, rel=0.02
    )


@pytest.mark.parametrize("parameters", [{"bars": 0}, {"material_limit": 40}])
def test_impossible_settings_are_refused(parameters: dict[str, Any]) -> None:
    with pytest.raises(ComponentError) as caught:
        problems.create("cantilever_beam", parameters)
    assert caught.value.code is IssueCode.INVALID_COMPONENT_PARAMETERS


def test_low_values_are_better_and_the_bounds_are_fixed() -> None:
    problem = create_cantilever_beam()
    assert problem.objective_direction is ObjectiveDirection.MINIMIZE
    assert not problem.space_replaceable
