"""Tests of the splitter problem with the real BeamZ."""

import os

import numpy as np
import pytest

from samabench.problems import light_splitter
from samabench.registry.builtins import problems
from tests.unit.contracts.checks import check_problem

pytestmark = pytest.mark.slow
PUBLISHED = [0.5, 0.5, 0.6, 0.7, 0.9, 1.26, 1.4, 1.4, 1.4, 1.4, 1.31, 1.2, 1.2]


def test_splitter_works_like_every_other_problem() -> None:
    pytest.importorskip("beamz", reason="needs samabench[splitter]")
    check_problem("light_splitter")


def test_known_splitters_have_the_right_values() -> None:
    pytest.importorskip("beamz", reason="needs samabench[splitter]")
    cone = np.linspace(0.5, 1.2, 13)
    candidates = np.array([PUBLISHED, cone, [1.6] * 13])
    values = problems.create("light_splitter", {}).evaluate_batch(candidates)
    assert values == pytest.approx((0.1816, 1.5051, 0.6023), abs=0.001)


def test_program_is_compiled_only_for_the_first_splitter() -> None:
    pytest.importorskip("beamz", reason="needs samabench[splitter]")
    problem = problems.create("light_splitter", {})
    folder = light_splitter._compiled_programs().name
    problem.evaluate_batch(np.array([PUBLISHED]))
    compiled = set(os.listdir(folder))
    assert compiled
    problem.evaluate_batch(np.array([[0.7] * 13]))
    assert set(os.listdir(folder)) == compiled
