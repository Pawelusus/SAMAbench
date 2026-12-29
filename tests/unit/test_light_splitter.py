import sys

import numpy as np
import pytest

from samabench.core.arrays import FloatMatrix, FloatVector
from samabench.core.constants import ObjectiveDirection
from samabench.errors import ComponentError, IssueCode
from samabench.problems.light_splitter import LightSplitter
from samabench.registry.builtins import problems


def edge_of(widths: list[float]) -> FloatMatrix:
    """Return the edge that the simulation gets for these widths."""
    edges = []

    def simulate(edge: FloatMatrix) -> FloatVector:
        edges.append(edge)
        return np.ones(3)

    LightSplitter(simulate).evaluate_batch(np.array([widths]))
    return edges[0]


def test_value_is_the_mean_loss_of_all_wavelengths_in_decibels() -> None:
    # 0, 10 and 20 decibels
    splitter = LightSplitter(lambda edge: np.array([1, 0.1, 0.01]))
    assert splitter.evaluate_batch(np.ones((1, 13))) == pytest.approx((10,))


def test_edge_runs_through_all_widths() -> None:
    widths = [0.5, 0.5, 0.6, 0.7, 0.9, 1.26, 1.4, 1.4, 1.4, 1.4, 1.31, 1.2, 1.2]
    edge = edge_of(widths)[::10]
    assert edge[:, 0] == pytest.approx(np.arange(13) / 6)
    # The middle of the splitter is at 0, so the edge is half of the width above it.
    assert 2 * edge[:, 1] == pytest.approx(widths)


def test_splitter_is_never_thinner_than_a_tenth_of_a_micrometre() -> None:
    # The curve through these widths swings below 0.
    edge = edge_of([0.4] * 10 + [1.6, 0.4, 0.4])
    assert 2 * np.min(edge[:, 1]) == pytest.approx(0.1)


def test_low_values_are_better_and_the_bounds_are_fixed() -> None:
    assert LightSplitter.objective_direction is ObjectiveDirection.MINIMIZE
    assert not LightSplitter.space_replaceable


def test_missing_package_is_reported_with_the_extra_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "beamz", None)
    with pytest.raises(
        ComponentError, match=r"install samabench\[splitter\]"
    ) as caught:
        problems.create("light_splitter", {})
    assert caught.value.code is IssueCode.MISSING_OPTIONAL_DEPENDENCY
