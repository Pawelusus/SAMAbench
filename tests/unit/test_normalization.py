from dataclasses import asdict

import numpy as np
import pytest

from samabench.core.arrays import FloatVector
from samabench.core.constants import FeatureNormalization, TargetNormalization
from samabench.managed.normalization import Normalization
from samabench.registry.builtins import spaces

NOTHING = Normalization(FeatureNormalization.IDENTITY, TargetNormalization.IDENTITY)
BOTH = Normalization(FeatureNormalization.UNIT_CUBE, TargetNormalization.STANDARD)
FITNESS = np.array([2.0, 4.0, 6.0, 20.0])


def test_standard_scaling_gives_mean_zero_and_deviation_one() -> None:
    scale = BOTH.fitness_scale(FITNESS)
    scaled = scale.scale(FITNESS)
    assert asdict(scale) == {"kind": "standard", "mean": 8, "std": np.sqrt(50)}
    assert scaled == pytest.approx([-0.849, -0.566, -0.283, 1.697], abs=0.001)
    assert (scaled.mean(), scaled.std()) == pytest.approx((0, 1))


@pytest.mark.parametrize("normalization", [NOTHING, BOTH])
@pytest.mark.parametrize("fitness", [FITNESS, np.full(3, 5.0), np.array([-7.0])])
def test_restoring_undoes_the_scaling(
    normalization: Normalization, fitness: FloatVector
) -> None:
    scale = normalization.fitness_scale(fitness)
    assert np.isfinite(scale.scale(fitness)).all()
    assert scale.restore(scale.scale(fitness)) == pytest.approx(fitness)


def test_unit_cube_uses_the_features_of_the_space() -> None:
    space = spaces.create("continuous_space", {"lower": [0, 0], "upper": [200, 1]})
    X = np.array([[50.0, 0.5]])
    assert BOTH.to_features(X, space).tolist() == [[0.25, 0.5]]


def test_identity_leaves_everything_as_it_is() -> None:
    space = spaces.create("continuous_space", {"lower": [0], "upper": [200]})
    scale = NOTHING.fitness_scale(FITNESS)
    assert asdict(scale) == {"kind": "identity", "mean": None, "std": None}
    assert scale.scale(FITNESS).tolist() == FITNESS.tolist()
    assert NOTHING.to_features(np.array([[50.0]]), space).tolist() == [[50]]
