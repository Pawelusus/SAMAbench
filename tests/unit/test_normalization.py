import numpy as np
import pytest

from samabench.core.arrays import FloatVector
from samabench.core.constants import FeatureNormalization, TargetNormalization
from samabench.managed.normalization import Normalization

NOTHING = Normalization(FeatureNormalization.IDENTITY, TargetNormalization.IDENTITY)
BOTH = Normalization(FeatureNormalization.UNIT_CUBE, TargetNormalization.STANDARD)
FITNESS = np.array([2.0, 4.0, 6.0, 20.0])


@pytest.mark.parametrize("normalization", [NOTHING, BOTH])
@pytest.mark.parametrize("fitness", [FITNESS, np.full(3, 5.0), np.array([-7.0])])
def test_restoring_undoes_the_scaling(
    normalization: Normalization, fitness: FloatVector
) -> None:
    scale = normalization.fitness_scale(fitness)
    assert np.isfinite(scale.scale(fitness)).all()
    assert scale.restore(scale.scale(fitness)) == pytest.approx(fitness)
